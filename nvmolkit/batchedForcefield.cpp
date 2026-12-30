// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <GraphMol/Conformer.h>

#include <boost/python.hpp>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "nvmolkit/boost_python_utils.h"
#include "nvmolkit/device_result_python.h"
#include "nvmolkit/mmff_python_utils.h"
#include "rdkit_extensions/mmff_flattened_builder.h"
#include "rdkit_extensions/uff_flattened_builder.h"
#include "src/conformer/device_coord_result.h"
#include "src/forcefields/ff_utils.h"
#include "src/forcefields/forcefield_constraints.h"
#include "src/forcefields/mmff_batched_forcefield.h"
#include "src/forcefields/mmff_properties.h"
#include "src/forcefields/uff_batched_forcefield.h"
#include "src/hardware_options.h"
#include "src/minimizer/fire_minimizer.h"
#include "src/minimizer/mmff_minimize.h"
#include "src/minimizer/uff_minimize.h"
#include "src/utils/device_vector.h"

namespace bp = boost::python;

namespace {

enum class MinimizerKind {
  BFGS,
  FIRE
};

std::vector<std::vector<double>> splitGradients(const std::vector<double>& flatGrad,
                                                const std::vector<int>&    atomStarts,
                                                int                        dim) {
  std::vector<std::vector<double>> result;
  result.reserve(atomStarts.size() - 1);
  for (size_t i = 0; i + 1 < atomStarts.size(); ++i) {
    const int start = atomStarts[i] * dim;
    const int end   = atomStarts[i + 1] * dim;
    result.emplace_back(flatGrad.begin() + start, flatGrad.begin() + end);
  }
  return result;
}

bp::list reshapeToNested(const std::vector<double>& flat, const std::vector<int>& numConformersPerMol) {
  bp::list outer;
  size_t   idx = 0;
  for (const int nConfs : numConformersPerMol) {
    bp::list inner;
    for (int j = 0; j < nConfs; ++j) {
      inner.append(flat[idx++]);
    }
    outer.append(inner);
  }
  return outer;
}

bp::list reshapeGradientsToNested(const std::vector<std::vector<double>>& perSystem,
                                  const std::vector<int>&                 numConformersPerMol) {
  bp::list outer;
  size_t   idx = 0;
  for (const int nConfs : numConformersPerMol) {
    bp::list inner;
    for (int j = 0; j < nConfs; ++j) {
      inner.append(nvMolKit::vectorToList(perSystem[idx++]));
    }
    outer.append(inner);
  }
  return outer;
}

template <typename T, typename Convert>
bp::list nestedToList(const std::vector<std::vector<T>>& nested, Convert&& convert) {
  bp::list outer;
  for (const auto& innerVec : nested) {
    bp::list inner;
    for (const auto& val : innerVec) {
      inner.append(convert(val));
    }
    outer.append(inner);
  }
  return outer;
}

void throwIfCudaError(cudaError_t err, const std::string& context) {
  if (err != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error(context + ": " + cudaGetErrorString(err));
  }
}

template <typename T> std::vector<T> copyDeviceVector(nvMolKit::AsyncDeviceVector<T>& deviceVec) {
  std::vector<T> hostVec(deviceVec.size());
  deviceVec.copyToHost(hostVec);
  throwIfCudaError(cudaStreamSynchronize(deviceVec.stream()), "copyDeviceVector/sync");
  return hostVec;
}

void uploadConformerPositions(const std::vector<RDKit::ROMol*>&    mols,
                              nvMolKit::AsyncDeviceVector<double>& positionsDevice) {
  std::vector<double> allPositions;
  for (auto* mol : mols) {
    std::vector<double> pos;
    for (auto confIter = mol->beginConformers(); confIter != mol->endConformers(); ++confIter) {
      nvMolKit::confPosToVect(**confIter, pos);
      allPositions.insert(allPositions.end(), pos.begin(), pos.end());
    }
  }
  positionsDevice.copyFromHost(allPositions.data(), allPositions.size());
  throwIfCudaError(cudaStreamSynchronize(positionsDevice.stream()), "uploadConformerPositions/sync");
}

bp::list computeBatchedEnergy(nvMolKit::BatchedForcefield&         forcefield,
                              nvMolKit::AsyncDeviceVector<double>& positionsDevice,
                              nvMolKit::AsyncDeviceVector<double>& energyOutsDevice,
                              const std::vector<int>&              numConformersPerMol) {
  energyOutsDevice.zero();
  throwIfCudaError(forcefield.computeEnergy(energyOutsDevice.data(), positionsDevice.data()), "computeEnergy");
  return reshapeToNested(copyDeviceVector(energyOutsDevice), numConformersPerMol);
}

bp::list computeBatchedGradients(nvMolKit::BatchedForcefield&         forcefield,
                                 nvMolKit::AsyncDeviceVector<double>& positionsDevice,
                                 nvMolKit::AsyncDeviceVector<double>& gradDevice,
                                 const std::vector<int>&              numConformersPerMol) {
  gradDevice.zero();
  throwIfCudaError(forcefield.computeGradients(gradDevice.data(), positionsDevice.data()), "computeGradients");
  auto perSystem = splitGradients(copyDeviceVector(gradDevice), forcefield.atomStartsHost(), 3);
  return reshapeGradientsToNested(perSystem, numConformersPerMol);
}

// Coordinates of each conformer of one molecule, read from a wrapper's device positions.
bp::list downloadMolPositions(const nvMolKit::AsyncDeviceVector<double>& positionsDevice,
                              const std::vector<int>&                    atomStarts,
                              const std::vector<int>&                    numConformersPerMol,
                              const int                                  molIdx) {
  int firstConf = 0;
  for (int i = 0; i < molIdx; ++i) {
    firstConf += numConformersPerMol[i];
  }
  const int           lastConf = firstConf + numConformersPerMol[molIdx];
  const size_t        offset   = 3 * static_cast<size_t>(atomStarts[firstConf]);
  std::vector<double> flat(3 * static_cast<size_t>(atomStarts[lastConf]) - offset);
  throwIfCudaError(
    cudaMemcpy(flat.data(), positionsDevice.data() + offset, flat.size() * sizeof(double), cudaMemcpyDeviceToHost),
    "downloadMolPositions");
  bp::list result;
  for (int conf = firstConf; conf < lastConf; ++conf) {
    const auto begin = flat.begin() + (3 * static_cast<size_t>(atomStarts[conf]) - offset);
    const auto end   = flat.begin() + (3 * static_cast<size_t>(atomStarts[conf + 1]) - offset);
    result.append(nvMolKit::vectorToList(std::vector<double>(begin, end)));
  }
  return result;
}

// The wrapper's device positions in the layout the minimizers take as starting coordinates.
nvMolKit::DeviceCoordResult makeDeviceInput(const nvMolKit::AsyncDeviceVector<double>& positionsDevice,
                                            const std::vector<int>&                    atomStarts,
                                            const std::vector<int>&                    numConformersPerMol,
                                            const int                                  gpuId) {
  std::vector<int32_t> molIndices;
  std::vector<int32_t> confIndices;
  for (size_t molIdx = 0; molIdx < numConformersPerMol.size(); ++molIdx) {
    for (int confIdx = 0; confIdx < numConformersPerMol[molIdx]; ++confIdx) {
      molIndices.push_back(static_cast<int32_t>(molIdx));
      confIndices.push_back(confIdx);
    }
  }

  nvMolKit::DeviceCoordResult input;
  input.gpuId = gpuId;
  input.nMols = static_cast<int>(numConformersPerMol.size());
  input.positions.resize(positionsDevice.size());
  throwIfCudaError(cudaMemcpyAsync(input.positions.data(),
                                   positionsDevice.data(),
                                   positionsDevice.size() * sizeof(double),
                                   cudaMemcpyDeviceToDevice,
                                   input.positions.stream()),
                   "makeDeviceInput/positions");
  input.atomStarts.setFromVector(atomStarts);
  input.molIndices.setFromVector(molIndices);
  input.confIndices.setFromVector(confIndices);
  throwIfCudaError(cudaStreamSynchronize(input.positions.stream()), "makeDeviceInput/sync");
  return input;
}

MinimizerKind parseMinimizerKind(const std::string& name) {
  if (name == "BFGS" || name == "bfgs") {
    return MinimizerKind::BFGS;
  }
  if (name == "FIRE" || name == "fire") {
    return MinimizerKind::FIRE;
  }
  throw std::invalid_argument("Unknown minimizerKind '" + name + "'. Expected 'BFGS' or 'FIRE'.");
}

}  // namespace

template <typename Spec, typename Parser>
static std::vector<std::vector<Spec>> extractConstraintLists(const bp::list&    outerList,
                                                             const int          expectedSize,
                                                             const Parser&      parser,
                                                             const std::string& name) {
  if (bp::len(outerList) != expectedSize) {
    throw std::invalid_argument("Expected " + std::to_string(expectedSize) + " entries for " + name + ", got " +
                                std::to_string(bp::len(outerList)));
  }
  std::vector<std::vector<Spec>> allSpecs(expectedSize);
  for (int molIdx = 0; molIdx < expectedSize; ++molIdx) {
    const bp::list innerList = bp::extract<bp::list>(bp::object(outerList[molIdx]));
    auto&          specs     = allSpecs[molIdx];
    specs.reserve(bp::len(innerList));
    for (int j = 0; j < bp::len(innerList); ++j) {
      specs.push_back(parser(bp::extract<bp::tuple>(bp::object(innerList[j]))));
    }
  }
  return allSpecs;
}

static nvMolKit::ForceFieldConstraints::DistanceConstraintSpec parseDistanceConstraintTuple(const bp::tuple& value) {
  if (bp::len(value) != 7) {
    throw std::invalid_argument("Distance constraint tuples must have 7 elements");
  }
  return {bp::extract<int>(value[0]),
          bp::extract<int>(value[1]),
          bp::extract<bool>(value[2]),
          bp::extract<double>(value[3]),
          bp::extract<double>(value[4]),
          bp::extract<double>(value[5]),
          bp::extract<int>(value[6])};
}

static nvMolKit::ForceFieldConstraints::PositionConstraintSpec parsePositionConstraintTuple(const bp::tuple& value) {
  if (bp::len(value) != 4) {
    throw std::invalid_argument("Position constraint tuples must have 4 elements");
  }
  return {bp::extract<int>(value[0]),
          bp::extract<double>(value[1]),
          bp::extract<double>(value[2]),
          bp::extract<int>(value[3])};
}

static nvMolKit::ForceFieldConstraints::AngleConstraintSpec parseAngleConstraintTuple(const bp::tuple& value) {
  if (bp::len(value) != 8) {
    throw std::invalid_argument("Angle constraint tuples must have 8 elements");
  }
  return {bp::extract<int>(value[0]),
          bp::extract<int>(value[1]),
          bp::extract<int>(value[2]),
          bp::extract<bool>(value[3]),
          bp::extract<double>(value[4]),
          bp::extract<double>(value[5]),
          bp::extract<double>(value[6]),
          bp::extract<int>(value[7])};
}

static nvMolKit::ForceFieldConstraints::TorsionConstraintSpec parseTorsionConstraintTuple(const bp::tuple& value) {
  if (bp::len(value) != 9) {
    throw std::invalid_argument("Torsion constraint tuples must have 9 elements");
  }
  return {bp::extract<int>(value[0]),
          bp::extract<int>(value[1]),
          bp::extract<int>(value[2]),
          bp::extract<int>(value[3]),
          bp::extract<bool>(value[4]),
          bp::extract<double>(value[5]),
          bp::extract<double>(value[6]),
          bp::extract<double>(value[7]),
          bp::extract<int>(value[8])};
}

namespace FC = nvMolKit::ForceFieldConstraints;

static std::vector<std::vector<std::vector<double>>> extractReferencePositions(const bp::list&     snapshots,
                                                                               const RDKit::ROMol& mol) {
  const int                                     numConfs = static_cast<int>(mol.getNumConformers());
  std::vector<std::vector<std::vector<double>>> result(bp::len(snapshots));
  for (size_t i = 0; i < result.size(); ++i) {
    const bp::list confs = bp::extract<bp::list>(bp::object(snapshots[i]));
    if (bp::len(confs) != numConfs) {
      throw std::invalid_argument("Constraints were added when the molecule had " + std::to_string(bp::len(confs)) +
                                  " conformers, but it now has " + std::to_string(numConfs));
    }
    for (int confIdx = 0; confIdx < numConfs; ++confIdx) {
      result[i].push_back(nvMolKit::extractDoubleList(bp::extract<bp::list>(bp::object(confs[confIdx])),
                                                      3 * static_cast<int>(mol.getNumAtoms()),
                                                      "constraint reference positions"));
    }
  }
  return result;
}

static std::vector<FC::PerMolConstraints> extractAllConstraints(const bp::list&                   distanceConstraints,
                                                                const bp::list&                   positionConstraints,
                                                                const bp::list&                   angleConstraints,
                                                                const bp::list&                   torsionConstraints,
                                                                const bp::list&                   referencePositions,
                                                                const std::vector<RDKit::ROMol*>& mols) {
  const int  numMols      = static_cast<int>(mols.size());
  const auto distLists    = extractConstraintLists<FC::DistanceConstraintSpec>(distanceConstraints,
                                                                            numMols,
                                                                            parseDistanceConstraintTuple,
                                                                            "distance constraints");
  const auto posLists     = extractConstraintLists<FC::PositionConstraintSpec>(positionConstraints,
                                                                           numMols,
                                                                           parsePositionConstraintTuple,
                                                                           "position constraints");
  const auto angleLists   = extractConstraintLists<FC::AngleConstraintSpec>(angleConstraints,
                                                                          numMols,
                                                                          parseAngleConstraintTuple,
                                                                          "angle constraints");
  const auto torsionLists = extractConstraintLists<FC::TorsionConstraintSpec>(torsionConstraints,
                                                                              numMols,
                                                                              parseTorsionConstraintTuple,
                                                                              "torsion constraints");

  std::vector<FC::PerMolConstraints> result(numMols);
  for (int i = 0; i < numMols; ++i) {
    result[i] = {distLists[i],
                 posLists[i],
                 angleLists[i],
                 torsionLists[i],
                 extractReferencePositions(bp::extract<bp::list>(bp::object(referencePositions[i])), *mols[i])};
  }
  return result;
}

class NativeMMFFBatchedForcefield {
 public:
  NativeMMFFBatchedForcefield(const bp::list&                       molecules,
                              const bp::list&                       properties,
                              const bp::list&                       distanceConstraints,
                              const bp::list&                       positionConstraints,
                              const bp::list&                       angleConstraints,
                              const bp::list&                       torsionConstraints,
                              const bp::list&                       referencePositions,
                              const nvMolKit::BatchHardwareOptions& hwOpts,
                              const nvMolKit::PrecisionMode&        precision,
                              const bp::object&                     previous)
      : molecules_(molecules),
        hwOpts_(hwOpts),
        precision_(precision) {
    throwIfCudaError(cudaGetDevice(&gpuId_), "MMFF wrapper/cudaGetDevice");
    mols_             = nvMolKit::extractMolecules(molecules_);
    const int numMols = static_cast<int>(mols_.size());
    properties_       = nvMolKit::extractMMFFPropertiesList(properties, numMols);
    constraints_      = extractAllConstraints(distanceConstraints,
                                         positionConstraints,
                                         angleConstraints,
                                         torsionConstraints,
                                         referencePositions,
                                         mols_);

    buildForcefield();

    // A rebuilt wrapper keeps the positions a DEVICE-mode minimize left on the device, which the RDKit conformers
    // do not have.
    if (!previous.is_none()) {
      auto& rebuilt = bp::extract<NativeMMFFBatchedForcefield&>(previous)();
      if (rebuilt.positionsAheadOfConformers_ && rebuilt.positionsDevice_.size() == positionsDevice_.size()) {
        positionsDevice_.setFromVector(copyDeviceVector(rebuilt.positionsDevice_));
        positionsAheadOfConformers_ = true;
      }
    }
  }

  bp::list computeEnergy() {
    return computeBatchedEnergy(*forcefield_, positionsDevice_, energyOutsDevice_, numConformersPerMol_);
  }

  bp::list computeGradients() {
    return computeBatchedGradients(*forcefield_, positionsDevice_, gradDevice_, numConformersPerMol_);
  }

  bp::tuple minimize(int                         maxIters,
                     double                      gradTol,
                     const std::string&          minimizerKind,
                     const nvMolKit::FireOptions fireOptions) {
    const auto kind   = parseMinimizerKind(minimizerKind);
    auto       result = [&] {
      const nvMolKit::ScopedGilRelease release;
      return kind == MinimizerKind::FIRE ?
                     nvMolKit::MMFF::MMFFMinimizeMoleculesConfsFire(mols_,
                                                              maxIters,
                                                              fireOptions,
                                                              properties_,
                                                              constraints_,
                                                              hwOpts_,
                                                              nvMolKit::FireBackend::BATCHED,
                                                              nvMolKit::CoordinateOutput::RDKIT_CONFORMERS,
                                                              -1,
                                                              precision_) :
                     nvMolKit::MMFF::MMFFMinimizeMoleculesConfs(mols_,
                                                          maxIters,
                                                          gradTol,
                                                          properties_,
                                                          constraints_,
                                                          hwOpts_,
                                                          nvMolKit::BfgsBackend::HYBRID,
                                                          nvMolKit::CoordinateOutput::RDKIT_CONFORMERS,
                                                          -1,
                                                          nullptr,
                                                          precision_);
    }();

    uploadConformerPositions(mols_, positionsDevice_);
    positionsAheadOfConformers_ = false;

    return bp::make_tuple(nestedToList(result.energies, [](double v) { return v; }),
                          nestedToList(result.converged, [](int8_t v) { return v != 0; }));
  }

  bp::object minimizeDevice(int                         maxIters,
                            double                      gradTol,
                            int                         targetGpu,
                            const std::string&          minimizerKind,
                            const nvMolKit::FireOptions fireOptions) {
    if (targetGpu >= 0 && targetGpu != gpuId_) {
      throw std::invalid_argument(
        "MMFFBatchedForcefield.minimize(output=DEVICE) does not support target_gpu != wrapper GPU "
        "(" +
        std::to_string(targetGpu) + " vs " + std::to_string(gpuId_) +
        "). The wrapper's persistent device state lives on a single GPU; consolidating elsewhere "
        "would leave subsequent compute_energy/compute_gradients calls operating on stale "
        "coordinates. Use the standalone MMFFOptimizeMoleculesConfs(output=DEVICE, targetGpu=...) "
        "API for cross-GPU consolidation, or construct the wrapper on the desired GPU.");
    }
    const auto                                 kind = parseMinimizerKind(minimizerKind);
    // Unless a DEVICE-mode minimize has moved past them, start from the RDKit conformers, which the caller may have
    // edited.
    std::optional<nvMolKit::DeviceCoordResult> start;
    if (positionsAheadOfConformers_) {
      start = makeDeviceInput(positionsDevice_, forcefield_->atomStartsHost(), numConformersPerMol_, gpuId_);
    }
    const nvMolKit::DeviceCoordResult* deviceInput = start.has_value() ? &*start : nullptr;
    auto                               result      = [&] {
      const nvMolKit::ScopedGilRelease release;
      return kind == MinimizerKind::FIRE ?
                                                  nvMolKit::MMFF::MMFFMinimizeMoleculesConfsFire(mols_,
                                                              maxIters,
                                                              fireOptions,
                                                              properties_,
                                                              constraints_,
                                                              hwOpts_,
                                                              nvMolKit::FireBackend::BATCHED,
                                                              nvMolKit::CoordinateOutput::DEVICE,
                                                              gpuId_,
                                                              precision_,
                                                              deviceInput) :
                                                  nvMolKit::MMFF::MMFFMinimizeMoleculesConfs(mols_,
                                                          maxIters,
                                                          gradTol,
                                                          properties_,
                                                          constraints_,
                                                          hwOpts_,
                                                          nvMolKit::BfgsBackend::HYBRID,
                                                          nvMolKit::CoordinateOutput::DEVICE,
                                                          gpuId_,
                                                          deviceInput,
                                                          precision_);
    }();
    if (!result.device.has_value()) {
      throw std::runtime_error("MMFFMinimizeMoleculesConfs(DEVICE) returned no device result");
    }
    auto& dev = *result.device;
    if (dev.positions.size() != positionsDevice_.size()) {
      throw std::runtime_error("MMFFMinimizeMoleculesConfs(DEVICE) positions size does not match wrapper");
    }
    // Refresh the persistent positions buffer in-place so subsequent compute_energy /
    // compute_gradients calls see the optimized coords without a host roundtrip.
    throwIfCudaError(cudaMemcpyAsync(positionsDevice_.data(),
                                     dev.positions.data(),
                                     positionsDevice_.size() * sizeof(double),
                                     cudaMemcpyDeviceToDevice,
                                     positionsDevice_.stream()),
                     "MMFF minimizeDevice/positions refresh");
    throwIfCudaError(cudaStreamSynchronize(positionsDevice_.stream()), "MMFF minimizeDevice/positions refresh sync");
    positionsAheadOfConformers_ = true;
    return nvMolKit::buildOwningDevice3DResult(dev);
  }

  // Per-conformer coordinates of one molecule when a DEVICE-mode minimize has moved them past its RDKit conformers,
  // otherwise None.
  bp::object positionsAheadOfConformers(const int molIdx) {
    if (molIdx < 0 || molIdx >= static_cast<int>(mols_.size())) {
      throw std::out_of_range("Molecule index " + std::to_string(molIdx) + " out of range");
    }
    if (!positionsAheadOfConformers_ ||
        numConformersPerMol_[molIdx] != static_cast<int>(mols_[molIdx]->getNumConformers())) {
      return {};
    }
    return downloadMolPositions(positionsDevice_, forcefield_->atomStartsHost(), numConformersPerMol_, molIdx);
  }

  int gpuId() const { return gpuId_; }

 private:
  void buildForcefield() {
    const int                                  numMols = static_cast<int>(mols_.size());
    nvMolKit::MMFF::BatchedMolecularSystemHost systemHost;
    nvMolKit::BatchedForcefieldMetadata        metadata;
    numConformersPerMol_.resize(numMols);

    for (int molIdx = 0; molIdx < numMols; ++molIdx) {
      auto* mol          = mols_[molIdx];
      auto  baseContribs = nvMolKit::MMFF::constructForcefieldContribs(*mol, properties_[molIdx]);

      int confIdx = 0;
      for (auto confIter = mol->beginConformers(); confIter != mol->endConformers(); ++confIter, ++confIdx) {
        auto&               conf = **confIter;
        std::vector<double> positions;
        nvMolKit::confPosToVect(conf, positions);

        auto contribs = baseContribs;
        constraints_[molIdx].applyTo(contribs, positions, confIdx);

        nvMolKit::MMFF::addMoleculeToBatch(contribs, positions, systemHost, &metadata, molIdx, confIdx);
      }
      numConformersPerMol_[molIdx] = confIdx;
    }

    forcefield_ = std::make_unique<nvMolKit::MMFFBatchedForcefield>(systemHost, metadata, nullptr, precision_);
    positionsDevice_.setFromVector(systemHost.positions);
    gradDevice_.resize(forcefield_->totalPositions());
    energyOutsDevice_.resize(forcefield_->numMolecules());
  }

  // Keeps every molecule alive while the GIL is released, even if the caller's list changes.
  bp::tuple                             molecules_;
  std::vector<RDKit::ROMol*>            mols_;
  std::vector<nvMolKit::MMFFProperties> properties_;
  std::vector<FC::PerMolConstraints>    constraints_;
  nvMolKit::BatchHardwareOptions        hwOpts_;
  nvMolKit::PrecisionMode               precision_;

  std::unique_ptr<nvMolKit::MMFFBatchedForcefield> forcefield_;
  nvMolKit::AsyncDeviceVector<double>              positionsDevice_;
  nvMolKit::AsyncDeviceVector<double>              gradDevice_;
  nvMolKit::AsyncDeviceVector<double>              energyOutsDevice_;
  std::vector<int>                                 numConformersPerMol_;
  int                                              gpuId_                      = 0;
  bool                                             positionsAheadOfConformers_ = false;
};

class NativeUFFBatchedForcefield {
 public:
  NativeUFFBatchedForcefield(const bp::list&                       molecules,
                             const bp::list&                       vdwThresholds,
                             const bp::list&                       ignoreInterfragInteractions,
                             const bp::list&                       distanceConstraints,
                             const bp::list&                       positionConstraints,
                             const bp::list&                       angleConstraints,
                             const bp::list&                       torsionConstraints,
                             const bp::list&                       referencePositions,
                             const nvMolKit::BatchHardwareOptions& hwOpts,
                             const nvMolKit::PrecisionMode&        precision,
                             const bp::object&                     previous)
      : molecules_(molecules),
        hwOpts_(hwOpts),
        precision_(precision) {
    throwIfCudaError(cudaGetDevice(&gpuId_), "UFF wrapper/cudaGetDevice");
    mols_             = nvMolKit::extractMolecules(molecules_);
    const int numMols = static_cast<int>(mols_.size());
    vdwThresholds_    = nvMolKit::extractDoubleList(vdwThresholds, numMols, "vdwThreshold");
    ignoreInterfragInteractions_ =
      nvMolKit::extractBoolList(ignoreInterfragInteractions, numMols, "ignoreInterfragInteractions");
    constraints_ = extractAllConstraints(distanceConstraints,
                                         positionConstraints,
                                         angleConstraints,
                                         torsionConstraints,
                                         referencePositions,
                                         mols_);

    buildForcefield();

    // A rebuilt wrapper keeps the positions a DEVICE-mode minimize left on the device, which the RDKit conformers
    // do not have.
    if (!previous.is_none()) {
      auto& rebuilt = bp::extract<NativeUFFBatchedForcefield&>(previous)();
      if (rebuilt.positionsAheadOfConformers_ && rebuilt.positionsDevice_.size() == positionsDevice_.size()) {
        positionsDevice_.setFromVector(copyDeviceVector(rebuilt.positionsDevice_));
        positionsAheadOfConformers_ = true;
      }
    }
  }

  bp::list computeEnergy() {
    return computeBatchedEnergy(*forcefield_, positionsDevice_, energyOutsDevice_, numConformersPerMol_);
  }

  bp::list computeGradients() {
    return computeBatchedGradients(*forcefield_, positionsDevice_, gradDevice_, numConformersPerMol_);
  }

  bp::tuple minimize(int                         maxIters,
                     double                      gradTol,
                     const std::string&          minimizerKind,
                     const nvMolKit::FireOptions fireOptions) {
    const auto kind   = parseMinimizerKind(minimizerKind);
    auto       result = [&] {
      const nvMolKit::ScopedGilRelease release;
      return kind == MinimizerKind::FIRE ?
                     nvMolKit::UFF::UFFMinimizeMoleculesConfsFire(mols_,
                                                            maxIters,
                                                            fireOptions,
                                                            vdwThresholds_,
                                                            ignoreInterfragInteractions_,
                                                            constraints_,
                                                            hwOpts_,
                                                            nvMolKit::CoordinateOutput::RDKIT_CONFORMERS,
                                                            -1,
                                                            precision_) :
                     nvMolKit::UFF::UFFMinimizeMoleculesConfs(mols_,
                                                        maxIters,
                                                        gradTol,
                                                        vdwThresholds_,
                                                        ignoreInterfragInteractions_,
                                                        constraints_,
                                                        hwOpts_,
                                                        nvMolKit::CoordinateOutput::RDKIT_CONFORMERS,
                                                        -1,
                                                        nullptr,
                                                        precision_);
    }();

    uploadConformerPositions(mols_, positionsDevice_);
    positionsAheadOfConformers_ = false;

    return bp::make_tuple(nestedToList(result.energies, [](double v) { return v; }),
                          nestedToList(result.converged, [](int8_t v) { return v != 0; }));
  }

  bp::object minimizeDevice(int                         maxIters,
                            double                      gradTol,
                            int                         targetGpu,
                            const std::string&          minimizerKind,
                            const nvMolKit::FireOptions fireOptions) {
    if (targetGpu >= 0 && targetGpu != gpuId_) {
      throw std::invalid_argument(
        "UFFBatchedForcefield.minimize(output=DEVICE) does not support target_gpu != wrapper GPU "
        "(" +
        std::to_string(targetGpu) + " vs " + std::to_string(gpuId_) +
        "). The wrapper's persistent device state lives on a single GPU; consolidating elsewhere "
        "would leave subsequent compute_energy/compute_gradients calls operating on stale "
        "coordinates. Use the standalone UFFOptimizeMoleculesConfs(output=DEVICE, targetGpu=...) "
        "API for cross-GPU consolidation, or construct the wrapper on the desired GPU.");
    }
    const auto                                 kind = parseMinimizerKind(minimizerKind);
    // Unless a DEVICE-mode minimize has moved past them, start from the RDKit conformers, which the caller may have
    // edited.
    std::optional<nvMolKit::DeviceCoordResult> start;
    if (positionsAheadOfConformers_) {
      start = makeDeviceInput(positionsDevice_, forcefield_->atomStartsHost(), numConformersPerMol_, gpuId_);
    }
    const nvMolKit::DeviceCoordResult* deviceInput = start.has_value() ? &*start : nullptr;
    auto                               result      = [&] {
      const nvMolKit::ScopedGilRelease release;
      return kind == MinimizerKind::FIRE ?
                                                  nvMolKit::UFF::UFFMinimizeMoleculesConfsFire(mols_,
                                                            maxIters,
                                                            fireOptions,
                                                            vdwThresholds_,
                                                            ignoreInterfragInteractions_,
                                                            constraints_,
                                                            hwOpts_,
                                                            nvMolKit::CoordinateOutput::DEVICE,
                                                            gpuId_,
                                                            precision_,
                                                            deviceInput) :
                                                  nvMolKit::UFF::UFFMinimizeMoleculesConfs(mols_,
                                                        maxIters,
                                                        gradTol,
                                                        vdwThresholds_,
                                                        ignoreInterfragInteractions_,
                                                        constraints_,
                                                        hwOpts_,
                                                        nvMolKit::CoordinateOutput::DEVICE,
                                                        gpuId_,
                                                        deviceInput,
                                                        precision_);
    }();
    if (!result.device.has_value()) {
      throw std::runtime_error("UFFMinimizeMoleculesConfs(DEVICE) returned no device result");
    }
    auto& dev = *result.device;
    if (dev.positions.size() != positionsDevice_.size()) {
      throw std::runtime_error("UFFMinimizeMoleculesConfs(DEVICE) positions size does not match wrapper");
    }
    throwIfCudaError(cudaMemcpyAsync(positionsDevice_.data(),
                                     dev.positions.data(),
                                     positionsDevice_.size() * sizeof(double),
                                     cudaMemcpyDeviceToDevice,
                                     positionsDevice_.stream()),
                     "UFF minimizeDevice/positions refresh");
    throwIfCudaError(cudaStreamSynchronize(positionsDevice_.stream()), "UFF minimizeDevice/positions refresh sync");
    positionsAheadOfConformers_ = true;
    return nvMolKit::buildOwningDevice3DResult(dev);
  }

  // Per-conformer coordinates of one molecule when a DEVICE-mode minimize has moved them past its RDKit conformers,
  // otherwise None.
  bp::object positionsAheadOfConformers(const int molIdx) {
    if (molIdx < 0 || molIdx >= static_cast<int>(mols_.size())) {
      throw std::out_of_range("Molecule index " + std::to_string(molIdx) + " out of range");
    }
    if (!positionsAheadOfConformers_ ||
        numConformersPerMol_[molIdx] != static_cast<int>(mols_[molIdx]->getNumConformers())) {
      return {};
    }
    return downloadMolPositions(positionsDevice_, forcefield_->atomStartsHost(), numConformersPerMol_, molIdx);
  }

  int gpuId() const { return gpuId_; }

 private:
  void buildForcefield() {
    const int                                 numMols = static_cast<int>(mols_.size());
    nvMolKit::UFF::BatchedMolecularSystemHost systemHost;
    nvMolKit::BatchedForcefieldMetadata       metadata;
    numConformersPerMol_.resize(numMols);

    for (int molIdx = 0; molIdx < numMols; ++molIdx) {
      auto* mol     = mols_[molIdx];
      int   confIdx = 0;
      for (auto confIter = mol->beginConformers(); confIter != mol->endConformers(); ++confIter, ++confIdx) {
        auto&               conf = **confIter;
        std::vector<double> positions;
        nvMolKit::confPosToVect(conf, positions);

        auto contribs = nvMolKit::UFF::constructForcefieldContribs(*mol,
                                                                   vdwThresholds_[molIdx],
                                                                   conf.getId(),
                                                                   ignoreInterfragInteractions_[molIdx]);
        constraints_[molIdx].applyTo(contribs, positions, confIdx);

        nvMolKit::UFF::addMoleculeToBatch(contribs, positions, systemHost, metadata, molIdx, confIdx);
      }
      numConformersPerMol_[molIdx] = confIdx;
    }

    forcefield_ = std::make_unique<nvMolKit::UFFBatchedForcefield>(systemHost, metadata, nullptr, precision_);
    positionsDevice_.setFromVector(systemHost.positions);
    gradDevice_.resize(forcefield_->totalPositions());
    energyOutsDevice_.resize(forcefield_->numMolecules());
  }

  // Keeps every molecule alive while the GIL is released, even if the caller's list changes.
  bp::tuple                          molecules_;
  std::vector<RDKit::ROMol*>         mols_;
  std::vector<double>                vdwThresholds_;
  std::vector<bool>                  ignoreInterfragInteractions_;
  std::vector<FC::PerMolConstraints> constraints_;
  nvMolKit::BatchHardwareOptions     hwOpts_;
  nvMolKit::PrecisionMode            precision_;

  std::unique_ptr<nvMolKit::UFFBatchedForcefield> forcefield_;
  nvMolKit::AsyncDeviceVector<double>             positionsDevice_;
  nvMolKit::AsyncDeviceVector<double>             gradDevice_;
  nvMolKit::AsyncDeviceVector<double>             energyOutsDevice_;
  std::vector<int>                                numConformersPerMol_;
  int                                             gpuId_                      = 0;
  bool                                            positionsAheadOfConformers_ = false;
};

BOOST_PYTHON_MODULE(_batchedForcefield) {
  bp::class_<nvMolKit::MMFFProperties>("MMFFProperties")
    .def_readwrite("variant", &nvMolKit::MMFFProperties::variant)
    .def_readwrite("dielectricConstant", &nvMolKit::MMFFProperties::dielectricConstant)
    .def_readwrite("dielectricModel", &nvMolKit::MMFFProperties::dielectricModel)
    .def_readwrite("nonBondedThreshold", &nvMolKit::MMFFProperties::nonBondedThreshold)
    .def_readwrite("ignoreInterfragInteractions", &nvMolKit::MMFFProperties::ignoreInterfragInteractions)
    .def_readwrite("bondTerm", &nvMolKit::MMFFProperties::bondTerm)
    .def_readwrite("angleTerm", &nvMolKit::MMFFProperties::angleTerm)
    .def_readwrite("stretchBendTerm", &nvMolKit::MMFFProperties::stretchBendTerm)
    .def_readwrite("oopTerm", &nvMolKit::MMFFProperties::oopTerm)
    .def_readwrite("torsionTerm", &nvMolKit::MMFFProperties::torsionTerm)
    .def_readwrite("vdwTerm", &nvMolKit::MMFFProperties::vdwTerm)
    .def_readwrite("eleTerm", &nvMolKit::MMFFProperties::eleTerm);

  bp::def("buildMMFFPropertiesFromRDKit",
          &nvMolKit::buildMMFFPropertiesFromRDKit,
          (bp::arg("rdkit_properties"), bp::arg("non_bonded_threshold"), bp::arg("ignore_interfrag_interactions")),
          "Build an nvMolKit MMFFProperties transport from an RDKit MMFFMolProperties Python object.");

  bp::class_<NativeMMFFBatchedForcefield, boost::noncopyable>("NativeMMFFBatchedForcefield",
                                                              bp::init<const bp::list&,
                                                                       const bp::list&,
                                                                       const bp::list&,
                                                                       const bp::list&,
                                                                       const bp::list&,
                                                                       const bp::list&,
                                                                       const bp::list&,
                                                                       const nvMolKit::BatchHardwareOptions&,
                                                                       const nvMolKit::PrecisionMode&,
                                                                       const bp::object&>())
    .def("computeEnergy", &NativeMMFFBatchedForcefield::computeEnergy)
    .def("computeGradients", &NativeMMFFBatchedForcefield::computeGradients)
    .def("minimize", &NativeMMFFBatchedForcefield::minimize)
    .def("minimizeDevice", &NativeMMFFBatchedForcefield::minimizeDevice)
    .def("positionsAheadOfConformers", &NativeMMFFBatchedForcefield::positionsAheadOfConformers)
    .def("gpuId", &NativeMMFFBatchedForcefield::gpuId);

  bp::class_<NativeUFFBatchedForcefield, boost::noncopyable>("NativeUFFBatchedForcefield",
                                                             bp::init<const bp::list&,
                                                                      const bp::list&,
                                                                      const bp::list&,
                                                                      const bp::list&,
                                                                      const bp::list&,
                                                                      const bp::list&,
                                                                      const bp::list&,
                                                                      const bp::list&,
                                                                      const nvMolKit::BatchHardwareOptions&,
                                                                      const nvMolKit::PrecisionMode&,
                                                                      const bp::object&>())
    .def("computeEnergy", &NativeUFFBatchedForcefield::computeEnergy)
    .def("computeGradients", &NativeUFFBatchedForcefield::computeGradients)
    .def("minimize", &NativeUFFBatchedForcefield::minimize)
    .def("minimizeDevice", &NativeUFFBatchedForcefield::minimizeDevice)
    .def("positionsAheadOfConformers", &NativeUFFBatchedForcefield::positionsAheadOfConformers)
    .def("gpuId", &NativeUFFBatchedForcefield::gpuId);
}
