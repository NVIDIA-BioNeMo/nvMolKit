// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "src/minimizer/mmff_minimize.h"

#include <GraphMol/ROMol.h>
#include <omp.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

#include "rdkit_extensions/mmff_flattened_builder.h"
#include "src/conformer/ff_device_collect.h"
#include "src/forcefields/ff_utils.h"
#include "src/forcefields/mmff_batched_forcefield.h"
#include "src/minimizer/bfgs_common.h"
#include "src/minimizer/bfgs_minimize.h"
#include "src/utils/device_convert.h"
#include "src/utils/nvtx.h"
#include "src/utils/openmp_helpers.h"

namespace nvMolKit::MMFF {
namespace {

cudaError_t copyDeviceValues(float* dst, const double* src, const size_t count, cudaStream_t stream) {
  return detail::convertDeviceArray(dst, src, static_cast<int>(count), stream);
}

cudaError_t copyDeviceValues(double* dst, const float* src, const size_t count, cudaStream_t stream) {
  return detail::convertDeviceArray(dst, src, static_cast<int>(count), stream);
}

cudaError_t copyDeviceValues(double* dst, const double* src, const size_t count, cudaStream_t stream) {
  return cudaMemcpyAsync(dst, src, count * sizeof(double), cudaMemcpyDeviceToDevice, stream);
}

}  // namespace

//! Cached molecule-specific preprocessing
struct CachedMoleculeData {
  EnergyForceContribsHost ffParams;
};

//! Per-molecule MMFF atom typing/charges, shared across batch threads.
//!
//! RDKit's MMFFMolProperties constructor mutates the molecule it types (Kekulize,
//! setMMFFAromaticity, and a _MMFFSanitized property write), and setMMFFAromaticity runs on every
//! construction rather than only the first. Since a molecule's conformers can be spread over
//! several batches, building properties inside the batch loop had concurrent threads mutating the
//! same ROMol -- yielding wrong atom types (and so wrong energies) or a corrupted property dict.
//!
//! Build each molecule's properties exactly once instead. Only the first batch to touch a molecule
//! pays for it, and batches for other molecules never block, so preprocessing stays interleaved
//! with GPU work. The comparatively expensive contribs build stays per-batch and is read-only.
class SharedMolProperties {
 public:
  explicit SharedMolProperties(size_t numMols) : initFlags_(numMols), properties_(numMols) {}

  RDKit::MMFF::MMFFMolProperties* get(size_t molIdx, RDKit::ROMol& mol, const MMFFProperties& props) {
    std::call_once(initFlags_[molIdx], [&]() { properties_[molIdx] = makeMMFFMolProperties(mol, props); });
    return properties_[molIdx].get();
  }

 private:
  std::vector<std::once_flag>                                  initFlags_;
  std::vector<std::shared_ptr<RDKit::MMFF::MMFFMolProperties>> properties_;
};

std::vector<std::vector<double>> MMFFOptimizeMoleculesConfsBfgs(std::vector<RDKit::ROMol*>& mols,
                                                                const int                   maxIters,
                                                                const MMFFProperties&       properties,
                                                                const BatchHardwareOptions& perfOptions,
                                                                const BfgsBackend           backend,
                                                                PrecisionMode               precision) {
  return MMFFOptimizeMoleculesConfsBfgs(mols,
                                        maxIters,
                                        std::vector<MMFFProperties>(mols.size(), properties),
                                        perfOptions,
                                        backend,
                                        precision);
}

MMFFMinimizeResult MMFFMinimizeMoleculesConfs(std::vector<RDKit::ROMol*>&                                  mols,
                                              int                                                          maxIters,
                                              const double                                                 gradTol,
                                              const std::vector<MMFFProperties>&                           properties,
                                              const std::vector<ForceFieldConstraints::PerMolConstraints>& constraints,
                                              const BatchHardwareOptions&                                  perfOptions,
                                              const BfgsBackend                                            backend,
                                              const CoordinateOutput                                       output,
                                              int                                                          targetGpu,
                                              const DeviceCoordResult*                                     deviceInput,
                                              PrecisionMode                                                precision) {
  ScopedNvtxRange fullRange("BFGS MMFF Minimize Molecules Confs");
  maxIters = resolveIterationLimit(maxIters);

  if (properties.size() != mols.size()) {
    throw std::invalid_argument("Expected one MMFFProperties entry per molecule");
  }
  if (!constraints.empty() && constraints.size() != mols.size()) {
    throw std::invalid_argument("Expected one PerMolConstraints entry per molecule");
  }
  if (deviceInput != nullptr) {
    ForceFieldConstraints::requireReferencePositionsForDeviceInput(constraints);
  }

  const bool deviceOutput = output == CoordinateOutput::DEVICE;

  auto ctx = setupBatchExecution(perfOptions);

  if (deviceOutput) {
    if (targetGpu < 0) {
      targetGpu = ctx.devicesPerThread.empty() ? 0 : ctx.devicesPerThread.front();
    }
    if (std::find(ctx.devicesPerThread.begin(), ctx.devicesPerThread.end(), targetGpu) == ctx.devicesPerThread.end()) {
      throw std::invalid_argument(
        "targetGpu " + std::to_string(targetGpu) +
        " is not in the configured set of execution GPUs; pass it via perfOptions.gpuIds first.");
    }
  }

  std::vector<std::vector<double>> moleculeEnergies;
  const auto                       allConformers = flattenConformers(mols, moleculeEnergies);

  std::vector<std::vector<int8_t>> moleculeConverged(mols.size());
  for (size_t i = 0; i < mols.size(); ++i) {
    moleculeConverged[i].resize(moleculeEnergies[i].size(), 0);
  }

  // Build & validate the device-input index up front so per-batch broadcasts can do an O(1)
  // source lookup for each batch slot. The validation also catches mismatched conformer
  // counts/labels before we start any GPU work.
  detail::DeviceInputIndex deviceInputIndex;
  if (deviceInput != nullptr) {
    deviceInputIndex = detail::buildDeviceInputIndex(*deviceInput, allConformers);
  }
  const bool useDeviceInput = deviceInput != nullptr;

  const size_t totalConformers    = allConformers.size();
  const size_t effectiveBatchSize = (ctx.batchSize == 0) ? totalConformers : ctx.batchSize;

  if (totalConformers == 0) {
    if (deviceOutput) {
      std::vector<detail::DeviceCoordCollector> emptyCollectors;
      return {{}, {}, detail::finalizeOnTarget(emptyCollectors, targetGpu, static_cast<int>(mols.size()))};
    }
    return {moleculeEnergies, moleculeConverged, std::nullopt};
  }

  std::vector<ThreadLocalBuffers>           threadBuffers(ctx.numThreads);
  std::vector<detail::DeviceCoordCollector> deviceCollectors(deviceOutput ? ctx.numThreads : 0);
  if (deviceOutput) {
    for (int threadId = 0; threadId < ctx.numThreads; ++threadId) {
      auto& collector  = deviceCollectors[threadId];
      collector.gpuId  = ctx.devicesPerThread[threadId];
      collector.stream = ctx.streamPool[threadId].stream();
      collector.positions.setStream(collector.stream);
      collector.energies.setStream(collector.stream);
      collector.converged.setStream(collector.stream);
    }
  }
  SharedMolProperties             sharedMolProperties(mols.size());
  detail::OpenMPExceptionRegistry exceptionHandler;
#pragma omp parallel for num_threads(ctx.numThreads) schedule(dynamic) default(none) shared(allConformers,         \
                                                                                              moleculeEnergies,    \
                                                                                              moleculeConverged,   \
                                                                                              totalConformers,     \
                                                                                              effectiveBatchSize,  \
                                                                                              maxIters,            \
                                                                                              gradTol,             \
                                                                                              properties,          \
                                                                                              constraints,         \
                                                                                              ctx,                 \
                                                                                              threadBuffers,       \
                                                                                              deviceCollectors,    \
                                                                                              deviceOutput,        \
                                                                                              useDeviceInput,      \
                                                                                              deviceInput,         \
                                                                                              deviceInputIndex,    \
                                                                                              backend,             \
                                                                                              precision,           \
                                                                                              sharedMolProperties, \
                                                                                              exceptionHandler)
  for (size_t batchStart = 0; batchStart < totalConformers; batchStart += effectiveBatchSize) {
    try {
      std::unordered_map<RDKit::ROMol*, CachedMoleculeData> moleculeCache;
      ScopedNvtxRange                                       singleBatchRange("OpenMP loop thread");
      ScopedNvtxRange                                       setupBatchRange("OpenMP loop preprocessing");
      const int                                             threadId     = omp_get_thread_num();
      const int                                             executingGpu = ctx.devicesPerThread[threadId];
      const WithDevice                                      dev(executingGpu);
      const size_t batchEnd = std::min(batchStart + effectiveBatchSize, totalConformers);

      std::vector<nvMolKit::ConformerInfo> batchConformers(allConformers.begin() + batchStart,
                                                           allConformers.begin() + batchEnd);

      // Precompute per-batch source indices and atom counts when we'll broadcast device input.
      std::vector<int> batchSrcIndices;
      std::vector<int> batchAtomCounts;
      if (useDeviceInput) {
        batchSrcIndices.reserve(batchConformers.size());
        batchAtomCounts.reserve(batchConformers.size());
        for (size_t k = 0; k < batchConformers.size(); ++k) {
          batchSrcIndices.push_back(deviceInputIndex.conformerIndexBy[batchStart + k]);
          batchAtomCounts.push_back(static_cast<int>(batchConformers[k].mol->getNumAtoms()));
        }
      }

      cudaStream_t streamPtr = ctx.streamPool[threadId].stream();

      BatchedMolecularSystemHost systemHost;
      BatchedForcefieldMetadata  metadata;
      std::vector<double>        pos;
      std::vector<uint32_t>      conformerAtomStarts;
      uint32_t                   currentAtomOffset = 0;

      for (const auto& confInfo : batchConformers) {
        auto*          mol      = confInfo.mol;
        const uint32_t numAtoms = mol->getNumAtoms();

        auto it = moleculeCache.find(mol);
        if (it == moleculeCache.end()) {
          ScopedNvtxRange       computeCacheRange("Preprocess single molecule");
          CachedMoleculeData    cached;
          const MMFFProperties& molProps          = properties[confInfo.molIdx];
          // Atom typing is shared and built once per molecule; the contribs build below is
          // read-only and stays per-batch.
          auto*                 mmffMolProperties = sharedMolProperties.get(confInfo.molIdx, *mol, molProps);
          cached.ffParams                         = constructForcefieldContribs(*mol,
                                                        mmffMolProperties,
                                                        molProps.nonBondedThreshold,
                                                        /*confId=*/-1,
                                                        molProps.ignoreInterfragInteractions);
          it                                      = moleculeCache.insert({mol, std::move(cached)}).first;
        }

        ScopedNvtxRange addToBatchRange("Add conformer to batch data");
        conformerAtomStarts.push_back(currentAtomOffset);
        currentAtomOffset += numAtoms;

        nvMolKit::confPosToVect(*confInfo.conformer, pos);

        auto contribs = it->second.ffParams;
        if (!constraints.empty()) {
          constraints[confInfo.molIdx].applyTo(contribs, pos, confInfo.confIdx);
        }
        nvMolKit::MMFF::addMoleculeToBatch(contribs, pos, systemHost, &metadata, confInfo.molIdx, confInfo.confIdx);
      }

      auto& buffers = threadBuffers[threadId];
      buffers.ensureCapacity(systemHost.positions.size(), batchConformers.size());
      std::copy(systemHost.positions.begin(), systemHost.positions.end(), buffers.initialPositions.begin());

      auto minimizeBatch = [&](auto& bfgsMinimizer) {
        const auto effectiveBackend = bfgsMinimizer.resolveBackend(systemHost.indices.atomStarts);
        setupBatchRange.pop();

        const AsyncDeviceVector<double>* finalPositions = nullptr;
        const AsyncDeviceVector<double>* finalEnergies  = nullptr;
        AsyncDeviceVector<double>        positionsDevice;
        AsyncDeviceVector<double>        gradDevice;
        AsyncDeviceVector<double>        energyOutsDevice;

        if (effectiveBackend == BfgsBackend::BATCHED) {
          MMFFBatchedForcefield forcefield(systemHost, metadata, streamPtr, precision);
          positionsDevice.setStream(streamPtr);
          gradDevice.setStream(streamPtr);
          energyOutsDevice.setStream(streamPtr);
          positionsDevice.resize(systemHost.positions.size());
          positionsDevice.copyFromHost(buffers.initialPositions.data(), systemHost.positions.size());
          if (useDeviceInput) {
            detail::broadcastDeviceInputBatch(*deviceInput,
                                              deviceInputIndex,
                                              batchSrcIndices,
                                              batchAtomCounts,
                                              executingGpu,
                                              streamPtr,
                                              positionsDevice);
          }
          gradDevice.resize(systemHost.positions.size());
          gradDevice.zero();
          energyOutsDevice.resize(batchConformers.size());
          energyOutsDevice.zero();

          bfgsMinimizer.minimize(maxIters, gradTol, forcefield, positionsDevice, gradDevice, energyOutsDevice);

          finalPositions = &positionsDevice;
          finalEnergies  = &energyOutsDevice;

          if (!deviceOutput) {
            ScopedNvtxRange finalizeBatchRange("OpenMP loop finalizing batch");
            positionsDevice.copyToHost(buffers.positions.data(), positionsDevice.size());
            energyOutsDevice.copyToHost(buffers.energies.data(), energyOutsDevice.size());
            cudaStreamSynchronize(streamPtr);
          }
        } else {
          positionsDevice.setStream(streamPtr);
          energyOutsDevice.setStream(streamPtr);
          positionsDevice.resize(systemHost.positions.size());
          positionsDevice.copyFromHost(buffers.initialPositions.data(), systemHost.positions.size());
          if (useDeviceInput) {
            detail::broadcastDeviceInputBatch(*deviceInput,
                                              deviceInputIndex,
                                              batchSrcIndices,
                                              batchAtomCounts,
                                              executingGpu,
                                              streamPtr,
                                              positionsDevice);
          }

          typename std::decay_t<decltype(bfgsMinimizer)>::MMFFDeviceBuffers device;
          nvMolKit::MMFF::setStreams(device, streamPtr);
          nvMolKit::MMFF::sendContribsAndIndicesToDevice(systemHost, device);
          nvMolKit::MMFF::allocateIntermediateBuffers(systemHost, device);
          device.positions.resize(systemHost.positions.size());
          cudaCheckError(
            copyDeviceValues(device.positions.data(), positionsDevice.data(), positionsDevice.size(), streamPtr));
          device.grad.resize(systemHost.positions.size());
          device.grad.zero();

          bfgsMinimizer.minimizeWithMMFF(maxIters, gradTol, systemHost.indices.atomStarts, device);

          energyOutsDevice.resize(device.energyOuts.size());
          cudaCheckError(
            copyDeviceValues(positionsDevice.data(), device.positions.data(), device.positions.size(), streamPtr));
          cudaCheckError(
            copyDeviceValues(energyOutsDevice.data(), device.energyOuts.data(), device.energyOuts.size(), streamPtr));

          finalPositions = &positionsDevice;
          finalEnergies  = &energyOutsDevice;

          if (!deviceOutput) {
            ScopedNvtxRange finalizeBatchRange("OpenMP loop finalizing batch");
            positionsDevice.copyToHost(buffers.positions.data(), positionsDevice.size());
            energyOutsDevice.copyToHost(buffers.energies.data(), energyOutsDevice.size());
            cudaStreamSynchronize(streamPtr);
          }
        }

        if (deviceOutput) {
          detail::appendBatch(batchConformers,
                              *finalPositions,
                              *finalEnergies,
                              bfgsMinimizer.statuses_,
                              deviceCollectors[threadId]);
        } else {
          std::vector<int16_t> statusesHost(batchConformers.size());
          bfgsMinimizer.statuses_.copyToHost(statusesHost.data(), batchConformers.size());
          cudaStreamSynchronize(streamPtr);

          writeBackResults(batchConformers, conformerAtomStarts, buffers, moleculeEnergies);

          for (size_t i = 0; i < batchConformers.size(); ++i) {
            const auto& confInfo                                 = batchConformers[i];
            moleculeConverged[confInfo.molIdx][confInfo.confIdx] = static_cast<int8_t>(statusesHost[i] == 0);
          }
        }
      };

      if (usesSinglePrecision(precision)) {
        BfgsBatchMinimizerSingle bfgsMinimizer(/*dataDim=*/3, nvMolKit::DebugLevel::NONE, true, streamPtr, backend);
        minimizeBatch(bfgsMinimizer);
      } else {
        BfgsBatchMinimizer bfgsMinimizer(/*dataDim=*/3, nvMolKit::DebugLevel::NONE, true, streamPtr, backend);
        minimizeBatch(bfgsMinimizer);
      }
    } catch (...) {
      exceptionHandler.store(std::current_exception());
    }
  }
  exceptionHandler.rethrow();
  if (deviceOutput) {
    return {{}, {}, detail::finalizeOnTarget(deviceCollectors, targetGpu, static_cast<int>(mols.size()))};
  }
  return {moleculeEnergies, moleculeConverged, std::nullopt};
}

std::vector<std::vector<double>> MMFFOptimizeMoleculesConfsBfgs(std::vector<RDKit::ROMol*>&        mols,
                                                                const int                          maxIters,
                                                                const std::vector<MMFFProperties>& properties,
                                                                const BatchHardwareOptions&        perfOptions,
                                                                const BfgsBackend                  backend,
                                                                PrecisionMode                      precision) {
  return MMFFMinimizeMoleculesConfs(mols,
                                    maxIters,
                                    1e-4,
                                    properties,
                                    {},
                                    perfOptions,
                                    backend,
                                    CoordinateOutput::RDKIT_CONFORMERS,
                                    -1,
                                    nullptr,
                                    precision)
    .energies;
}

MMFFMinimizeResult MMFFMinimizeMoleculesConfsFire(
  std::vector<RDKit::ROMol*>&                                  mols,
  int                                                          maxIters,
  const FireOptions&                                           fireOptions,
  const std::vector<MMFFProperties>&                           propertiesIn,
  const std::vector<ForceFieldConstraints::PerMolConstraints>& constraints,
  const BatchHardwareOptions&                                  perfOptions,
  const FireBackend                                            backend,
  const CoordinateOutput                                       output,
  int                                                          targetGpu,
  PrecisionMode                                                precision,
  const DeviceCoordResult*                                     deviceInput) {
  ScopedNvtxRange fullRange("FIRE MMFF Minimize Molecules Confs");
  maxIters = resolveIterationLimit(maxIters);

  std::vector<MMFFProperties> properties = propertiesIn;
  if (properties.empty()) {
    properties.assign(mols.size(), MMFFProperties{});
  } else if (properties.size() != mols.size()) {
    throw std::invalid_argument("Expected one MMFFProperties entry per molecule");
  }
  if (!constraints.empty() && constraints.size() != mols.size()) {
    throw std::invalid_argument("Expected one PerMolConstraints entry per molecule");
  }
  if (deviceInput != nullptr) {
    ForceFieldConstraints::requireReferencePositionsForDeviceInput(constraints);
  }

  const bool deviceOutput = output == CoordinateOutput::DEVICE;

  auto ctx = setupBatchExecution(perfOptions);
  if (deviceOutput) {
    if (targetGpu < 0) {
      targetGpu = ctx.devicesPerThread.empty() ? 0 : ctx.devicesPerThread.front();
    }
    if (std::find(ctx.devicesPerThread.begin(), ctx.devicesPerThread.end(), targetGpu) == ctx.devicesPerThread.end()) {
      throw std::invalid_argument(
        "targetGpu " + std::to_string(targetGpu) +
        " is not in the configured set of execution GPUs; pass it via perfOptions.gpuIds first.");
    }
  }

  std::vector<std::vector<double>> moleculeEnergies;
  const auto                       allConformers = flattenConformers(mols, moleculeEnergies);

  std::vector<std::vector<int8_t>> moleculeConverged(mols.size());
  for (size_t i = 0; i < mols.size(); ++i) {
    moleculeConverged[i].resize(moleculeEnergies[i].size(), 0);
  }

  detail::DeviceInputIndex deviceInputIndex;
  if (deviceInput != nullptr) {
    deviceInputIndex = detail::buildDeviceInputIndex(*deviceInput, allConformers);
  }
  const bool useDeviceInput = deviceInput != nullptr;

  const size_t totalConformers    = allConformers.size();
  const size_t effectiveBatchSize = (ctx.batchSize == 0) ? totalConformers : ctx.batchSize;

  if (totalConformers == 0) {
    if (deviceOutput) {
      std::vector<detail::DeviceCoordCollector> emptyCollectors;
      return {{}, {}, detail::finalizeOnTarget(emptyCollectors, targetGpu, static_cast<int>(mols.size()))};
    }
    return {moleculeEnergies, moleculeConverged, std::nullopt};
  }

  std::vector<ThreadLocalBuffers>           threadBuffers(ctx.numThreads);
  std::vector<detail::DeviceCoordCollector> deviceCollectors(deviceOutput ? ctx.numThreads : 0);
  if (deviceOutput) {
    for (int threadId = 0; threadId < ctx.numThreads; ++threadId) {
      auto& collector  = deviceCollectors[threadId];
      collector.gpuId  = ctx.devicesPerThread[threadId];
      collector.stream = ctx.streamPool[threadId].stream();
      collector.positions.setStream(collector.stream);
      collector.energies.setStream(collector.stream);
      collector.converged.setStream(collector.stream);
    }
  }
  SharedMolProperties             sharedMolProperties(mols.size());
  detail::OpenMPExceptionRegistry exceptionHandler;
#pragma omp parallel for num_threads(ctx.numThreads) schedule(dynamic) default(none) shared(allConformers,         \
                                                                                              moleculeEnergies,    \
                                                                                              moleculeConverged,   \
                                                                                              totalConformers,     \
                                                                                              effectiveBatchSize,  \
                                                                                              maxIters,            \
                                                                                              fireOptions,         \
                                                                                              properties,          \
                                                                                              constraints,         \
                                                                                              ctx,                 \
                                                                                              threadBuffers,       \
                                                                                              deviceCollectors,    \
                                                                                              deviceOutput,        \
                                                                                              useDeviceInput,      \
                                                                                              deviceInput,         \
                                                                                              deviceInputIndex,    \
                                                                                              backend,             \
                                                                                              precision,           \
                                                                                              sharedMolProperties, \
                                                                                              exceptionHandler)
  for (size_t batchStart = 0; batchStart < totalConformers; batchStart += effectiveBatchSize) {
    try {
      std::unordered_map<RDKit::ROMol*, CachedMoleculeData> moleculeCache;
      ScopedNvtxRange                                       singleBatchRange("OpenMP loop thread");
      ScopedNvtxRange                                       setupBatchRange("OpenMP loop preprocessing");
      const int                                             threadId     = omp_get_thread_num();
      const int                                             executingGpu = ctx.devicesPerThread[threadId];
      const WithDevice                                      dev(executingGpu);
      const size_t                         batchEnd = std::min(batchStart + effectiveBatchSize, totalConformers);
      std::vector<nvMolKit::ConformerInfo> batchConformers(allConformers.begin() + batchStart,
                                                           allConformers.begin() + batchEnd);
      cudaStream_t                         streamPtr = ctx.streamPool[threadId].stream();
      BatchedMolecularSystemHost           systemHost;
      BatchedForcefieldMetadata            metadata;
      std::vector<double>                  pos;
      std::vector<double>                  massesPerAtom;
      std::vector<uint32_t>                conformerAtomStarts;
      uint32_t                             currentAtomOffset = 0;

      std::vector<int> batchSrcIndices;
      std::vector<int> batchAtomCounts;
      if (useDeviceInput) {
        batchSrcIndices.reserve(batchConformers.size());
        batchAtomCounts.reserve(batchConformers.size());
        for (size_t k = 0; k < batchConformers.size(); ++k) {
          batchSrcIndices.push_back(deviceInputIndex.conformerIndexBy[batchStart + k]);
          batchAtomCounts.push_back(static_cast<int>(batchConformers[k].mol->getNumAtoms()));
        }
      }

      for (const auto& confInfo : batchConformers) {
        auto*          mol      = confInfo.mol;
        const uint32_t numAtoms = mol->getNumAtoms();

        auto it = moleculeCache.find(mol);
        if (it == moleculeCache.end()) {
          ScopedNvtxRange       computeCacheRange("Preprocess single molecule");
          CachedMoleculeData    cached;
          const MMFFProperties& molProps          = properties[confInfo.molIdx];
          // Atom typing is shared and built once per molecule; the contribs build below is
          // read-only and stays per-batch.
          auto*                 mmffMolProperties = sharedMolProperties.get(confInfo.molIdx, *mol, molProps);
          cached.ffParams                         = constructForcefieldContribs(*mol,
                                                        mmffMolProperties,
                                                        molProps.nonBondedThreshold,
                                                        /*confId=*/-1,
                                                        molProps.ignoreInterfragInteractions);
          it                                      = moleculeCache.insert({mol, std::move(cached)}).first;
        }

        ScopedNvtxRange addToBatchRange("Add conformer to batch data");
        for (uint32_t atomIdx = 0; atomIdx < numAtoms; ++atomIdx) {
          massesPerAtom.push_back(mol->getAtomWithIdx(atomIdx)->getMass());
        }

        conformerAtomStarts.push_back(currentAtomOffset);
        currentAtomOffset += numAtoms;

        nvMolKit::confPosToVect(*confInfo.conformer, pos);
        auto contribs = it->second.ffParams;
        if (!constraints.empty()) {
          constraints[confInfo.molIdx].applyTo(contribs, pos, confInfo.confIdx);
        }
        nvMolKit::MMFF::addMoleculeToBatch(contribs, pos, systemHost, &metadata, confInfo.molIdx, confInfo.confIdx);
      }

      auto& buffers = threadBuffers[threadId];
      buffers.ensureCapacity(systemHost.positions.size(), batchConformers.size());
      std::copy(systemHost.positions.begin(), systemHost.positions.end(), buffers.initialPositions.begin());

      auto minimizeBatch = [&](auto& fireMinimizer) {
        if (fireOptions.useMass) {
          fireMinimizer.setMasses(massesPerAtom);
        }
        const auto effectiveBackend = fireMinimizer.resolveBackend(systemHost.indices.atomStarts);
        setupBatchRange.pop();

        const AsyncDeviceVector<double>* finalPositions = nullptr;
        const AsyncDeviceVector<double>* finalEnergies  = nullptr;
        AsyncDeviceVector<double>        positionsDevice;
        AsyncDeviceVector<double>        gradDevice;
        AsyncDeviceVector<double>        energyOutsDevice;

        if (effectiveBackend == FireBackend::BATCHED) {
          MMFFBatchedForcefield forcefield(systemHost, metadata, streamPtr, precision);
          positionsDevice.setStream(streamPtr);
          gradDevice.setStream(streamPtr);
          energyOutsDevice.setStream(streamPtr);
          positionsDevice.resize(systemHost.positions.size());
          positionsDevice.copyFromHost(buffers.initialPositions.data(), systemHost.positions.size());
          if (useDeviceInput) {
            detail::broadcastDeviceInputBatch(*deviceInput,
                                              deviceInputIndex,
                                              batchSrcIndices,
                                              batchAtomCounts,
                                              executingGpu,
                                              streamPtr,
                                              positionsDevice);
          }
          gradDevice.resize(systemHost.positions.size());
          gradDevice.zero();
          energyOutsDevice.resize(batchConformers.size());
          energyOutsDevice.zero();

          fireMinimizer
            .minimize(maxIters, fireOptions.gradTol, forcefield, positionsDevice, gradDevice, energyOutsDevice);

          forcefield.computeEnergy(energyOutsDevice.data(), positionsDevice.data(), nullptr, streamPtr);

          finalPositions = &positionsDevice;
          finalEnergies  = &energyOutsDevice;

          if (!deviceOutput) {
            ScopedNvtxRange finalizeBatchRange("OpenMP loop finalizing batch");
            positionsDevice.copyToHost(buffers.positions.data(), positionsDevice.size());
            energyOutsDevice.copyToHost(buffers.energies.data(), energyOutsDevice.size());
            cudaStreamSynchronize(streamPtr);
          }
        } else {
          positionsDevice.setStream(streamPtr);
          energyOutsDevice.setStream(streamPtr);
          positionsDevice.resize(systemHost.positions.size());
          positionsDevice.copyFromHost(buffers.initialPositions.data(), systemHost.positions.size());
          if (useDeviceInput) {
            detail::broadcastDeviceInputBatch(*deviceInput,
                                              deviceInputIndex,
                                              batchSrcIndices,
                                              batchAtomCounts,
                                              executingGpu,
                                              streamPtr,
                                              positionsDevice);
          }

          typename std::decay_t<decltype(fireMinimizer)>::MMFFDeviceBuffers device;
          nvMolKit::MMFF::setStreams(device, streamPtr);
          nvMolKit::MMFF::sendContribsAndIndicesToDevice(systemHost, device);
          nvMolKit::MMFF::allocateIntermediateBuffers(systemHost, device);
          device.positions.resize(systemHost.positions.size());
          cudaCheckError(
            copyDeviceValues(device.positions.data(), positionsDevice.data(), positionsDevice.size(), streamPtr));
          device.grad.resize(systemHost.positions.size());
          device.grad.zero();

          fireMinimizer.minimizeWithMMFF(maxIters, fireOptions.gradTol, systemHost.indices.atomStarts, device);

          energyOutsDevice.resize(device.energyOuts.size());
          cudaCheckError(
            copyDeviceValues(positionsDevice.data(), device.positions.data(), device.positions.size(), streamPtr));
          cudaCheckError(
            copyDeviceValues(energyOutsDevice.data(), device.energyOuts.data(), device.energyOuts.size(), streamPtr));

          finalPositions = &positionsDevice;
          finalEnergies  = &energyOutsDevice;

          if (!deviceOutput) {
            ScopedNvtxRange finalizeBatchRange("OpenMP loop finalizing batch");
            positionsDevice.copyToHost(buffers.positions.data(), positionsDevice.size());
            energyOutsDevice.copyToHost(buffers.energies.data(), energyOutsDevice.size());
            cudaStreamSynchronize(streamPtr);
          }
        }

        if (deviceOutput) {
          detail::appendBatch(batchConformers,
                              *finalPositions,
                              *finalEnergies,
                              fireMinimizer.statuses(),
                              deviceCollectors[threadId]);
        } else {
          std::vector<uint8_t> statusesHost(batchConformers.size());
          fireMinimizer.statuses().copyToHost(statusesHost.data(), batchConformers.size());
          cudaStreamSynchronize(streamPtr);

          writeBackResults(batchConformers, conformerAtomStarts, buffers, moleculeEnergies);

          for (size_t i = 0; i < batchConformers.size(); ++i) {
            const auto& confInfo                                 = batchConformers[i];
            moleculeConverged[confInfo.molIdx][confInfo.confIdx] = static_cast<int8_t>(statusesHost[i] == 0);
          }
        }
      };

      if (usesSinglePrecision(precision)) {
        FireBatchMinimizerSingle fireMinimizer(/*dataDim=*/3, fireOptions, streamPtr, /*debugMode=*/false, backend);
        minimizeBatch(fireMinimizer);
      } else {
        FireBatchMinimizer fireMinimizer(/*dataDim=*/3, fireOptions, streamPtr, /*debugMode=*/false, backend);
        minimizeBatch(fireMinimizer);
      }

    } catch (...) {
      exceptionHandler.store(std::current_exception());
    }
  }
  exceptionHandler.rethrow();
  if (deviceOutput) {
    return {{}, {}, detail::finalizeOnTarget(deviceCollectors, targetGpu, static_cast<int>(mols.size()))};
  }
  return {moleculeEnergies, moleculeConverged, std::nullopt};
}

std::vector<std::vector<double>> MMFFOptimizeMoleculesConfsFire(std::vector<RDKit::ROMol*>&        mols,
                                                                const int                          maxIters,
                                                                const FireOptions&                 fireOptions,
                                                                const std::vector<MMFFProperties>& properties,
                                                                const BatchHardwareOptions&        perfOptions,
                                                                const FireBackend                  backend,
                                                                PrecisionMode                      precision) {
  return MMFFMinimizeMoleculesConfsFire(mols,
                                        maxIters,
                                        fireOptions,
                                        properties,
                                        {},
                                        perfOptions,
                                        backend,
                                        CoordinateOutput::RDKIT_CONFORMERS,
                                        -1,
                                        precision)
    .energies;
}

}  // namespace nvMolKit::MMFF
