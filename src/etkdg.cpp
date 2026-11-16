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

#include "src/etkdg.h"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <variant>

#include "rdkit_extensions/conformer_pruning.h"
#include "src/conformer/device_conformer_pruning.h"
#include "src/conformer/etkdg_device_collect.h"
#include "src/etkdg_impl.h"
#include "src/etkdg_stage_aio_minimization.h"
#include "src/etkdg_stage_coordgen.h"
#include "src/etkdg_stage_distgeom_minimize.h"
#include "src/etkdg_stage_etk_minimization.h"
#include "src/etkdg_stage_stereochem_checks.h"
#include "src/etkdg_stage_update_conformers.h"
#include "src/utils/cccl_compat.h"
#include "src/utils/device.h"
#include "src/utils/duplicate_molecules.h"
#include "src/utils/host_vector.h"
#include "src/utils/nvtx.h"
#include "src/utils/openmp_helpers.h"
#include "versions.h"

namespace nvMolKit {
namespace {

class ETKDGCollectDeviceCoordsStage final : public detail::ETKDGStage {
 public:
  ETKDGCollectDeviceCoordsStage(std::vector<int>                 batchGlobalMolIds,
                                std::vector<int>                 batchAttemptIds,
                                int                              dim,
                                detail::DeviceCoordCollectorCap& cap,
                                detail::DeviceCoordCollector&    collector)
      : batchGlobalMolIds_(std::move(batchGlobalMolIds)),
        batchAttemptIds_(std::move(batchAttemptIds)),
        dim_(dim),
        cap_(cap),
        collector_(collector) {}

  void execute(detail::ETKDGContext& ctx) override {
    detail::appendActive(ctx.systemDevice.positions,
                         ctx.systemHost.atomStarts,
                         ctx.activeThisStage,
                         dim_,
                         batchGlobalMolIds_,
                         batchAttemptIds_,
                         cap_,
                         collector_);
  }
  std::string name() const override { return "Collect Device Coords"; }

 private:
  std::vector<int>                 batchGlobalMolIds_;
  std::vector<int>                 batchAttemptIds_;
  int                              dim_;
  detail::DeviceCoordCollectorCap& cap_;
  detail::DeviceCoordCollector&    collector_;
};

// Per-molecule iteration limit. Matches RDKit: an unset (0) EmbedParameters::maxIterations means 10 * numAtoms of
// each molecule, and an explicit value applies to every molecule.
std::vector<int> calculateMaxIterations(const std::vector<RDKit::ROMol*>& mols, unsigned int maxIterations) {
  constexpr unsigned int kIterationsPerAtom = 10;
  std::vector<int>       result;
  result.reserve(mols.size());
  for (const auto& mol : mols) {
    result.push_back(static_cast<int>(maxIterations == 0 ? kIterationsPerAtom * mol->getNumAtoms() : maxIterations));
  }
  return result;
}

//! Throws if any molecule cannot be embedded, naming the input indices of all such molecules. Null pointers are left
//! to the caller.
void checkMoleculesCanBeEmbedded(const std::vector<RDKit::ROMol*>& mols, const bool eigenvalueCoordGen) {
  std::string emptyIndices;
  std::string unsanitizedIndices;
  std::string oversizedIndices;
  const auto  append = [](std::string& indices, const size_t idx) {
    indices += (indices.empty() ? "" : ", ") + std::to_string(idx);
  };
  for (size_t i = 0; i < mols.size(); ++i) {
    const auto* mol = mols[i];
    if (mol == nullptr) {
      continue;
    }
    if (mol->getNumAtoms() == 0) {
      append(emptyIndices, i);
    } else if (mol->needsUpdatePropertyCache()) {
      append(unsanitizedIndices, i);
    } else if (eigenvalueCoordGen && mol->getNumAtoms() > 256) {
      append(oversizedIndices, i);
    }
  }

  std::string message;
  const auto  addPart = [&message](const std::string& problem, const std::string& indices) {
    if (!indices.empty()) {
      message += (message.empty() ? "" : "; ") + problem + " at indices [" + indices + "]";
    }
  };
  addPart("Molecules with no atoms", emptyIndices);
  addPart("Molecules without computed valences (not sanitized)", unsanitizedIndices);
  addPart("Eigenvalue coordinate generation supports at most 256 atoms per molecule, exceeded", oversizedIndices);
  if (!message.empty()) {
    throw std::invalid_argument(message);
  }
}
}  // anonymous namespace

// TODO: The useRDKitCoordGen parameter will be removed once ETKDGCoordGenStage is optimized, after which we will
// exclusively use ETKDGCoordGenStage.
std::optional<DeviceCoordResult> embedMolecules(const std::vector<RDKit::ROMol*>&           mols,
                                                const RDKit::DGeomHelpers::EmbedParameters& params,
                                                int                                         confsPerMolecule,
                                                int                                         maxIterations,
                                                bool                                        debugMode,
                                                std::vector<std::vector<int16_t>>*          failures,
                                                const BatchHardwareOptions&                 hardwareOptions,
                                                BfgsBackend                                 backend,
                                                CoordinateOutput                            output,
                                                int                                         targetGpu,
                                                PrecisionMode                               precision) {
  const ScopedNvtxRange fullRange("EmbedMolecules");
  const bool            deviceOutput = output == CoordinateOutput::DEVICE;
  auto                  paramsCopy   = DGeomHelpers::normalizeEmbedParameters(params);
  DGeomHelpers::validateSupportedEmbedParameters(paramsCopy);
  checkMoleculesCanBeEmbedded(mols, !paramsCopy.useRandomCoords);

  // Validate inputs
  for (size_t i = 0; i < mols.size(); ++i) {
    const auto* mol = mols[i];
    if (mol == nullptr) {
      throw std::invalid_argument("Invalid molecule pointer at index " + std::to_string(i));
    }
  }
  // Conformers are written back per molecule, so a molecule can only be listed once. Device output keeps repeats.
  if (!deviceOutput) {
    throwIfDuplicateMolecules(mols, "Use confsPerMolecule for more conformers of one molecule, or pass a copy.");
  }

  // Default to 4 batches per GPU and 500 conformers per batch
  const int batchesPerGpu = hardwareOptions.batchesPerGpu == -1 ? 4 : hardwareOptions.batchesPerGpu;
  // Used by the OpenMP pragma below.
  // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
  const int numThreads =
    hardwareOptions.preprocessingThreads == -1 ? omp_get_max_threads() : hardwareOptions.preprocessingThreads;
  const int batchSize = hardwareOptions.batchSize == -1 ? 500 : hardwareOptions.batchSize;

  if (batchesPerGpu <= 0) {
    throw std::invalid_argument("batchesPerGpu must be greater than 0");
  }

  // Calculate actual batches needed and clamp batchesPerGpu if necessary
  const int actualBatchesNeeded =
    batchSize > 0 ? compat::ceil_div(static_cast<int>(mols.size()) * confsPerMolecule, batchSize) : 1;
  const int     effectivebatchesPerGpu = std::min(batchesPerGpu, actualBatchesNeeded);
  constexpr int dim                    = 4;  // ETKDG always uses 4D coordinates
#if RDKIT_AIO_ETKDG_API
  const bool useAllInOneETKDG = !paramsCopy.useLegacyImplementation;
#else
  constexpr bool useAllInOneETKDG = false;
#endif

  ScopedNvtxRange coordsRange("Init ETKDG");

  // Initialize context and arguments for unique molecules only
  std::vector<detail::EmbedArgs> eargs;
  eargs.resize(mols.size());

  // Pre-initialize RDKit internal data structures to avoid race conditions
  if (!mols.empty()) {
    detail::EmbedArgs dummyEarg;
    nvMolKit::DGeomHelpers::prepareEmbedderArgs(*mols[0], paramsCopy, dummyEarg);
  }

  std::vector<RDKit::ROMol*> sortedMols = mols;
  std::sort(sortedMols.begin(), sortedMols.end(), [](const RDKit::ROMol* mol1, const RDKit::ROMol* mol2) {
    return mol1->getNumAtoms() > mol2->getNumAtoms();
  });

  // Map from sorted index back to original-input index for device-output reporting. The same
  // ROMol* may appear multiple times in `mols`, so the mapping uses the first unmatched
  // original slot per sorted entry.
  std::vector<int> sortedToOriginal(sortedMols.size(), -1);
  if (deviceOutput) {
    std::vector<uint8_t> taken(mols.size(), 0);
    for (size_t sortedIdx = 0; sortedIdx < sortedMols.size(); ++sortedIdx) {
      for (size_t originalIdx = 0; originalIdx < mols.size(); ++originalIdx) {
        if (taken[originalIdx] == 0 && mols[originalIdx] == sortedMols[sortedIdx]) {
          sortedToOriginal[sortedIdx] = static_cast<int>(originalIdx);
          taken[originalIdx]          = 1;
          break;
        }
      }
    }
  }

  // Prepare embedder args for each unique molecule (without duplication)
  detail::OpenMPExceptionRegistry prepareExceptionRegistry;
#pragma omp parallel for num_threads(numThreads) default(none) \
  shared(sortedMols, eargs, paramsCopy, prepareExceptionRegistry)
  for (int i = 0; i < static_cast<int>(sortedMols.size()); i++) {
    try {
      RDKit::ROMol* mol  = sortedMols[i];
      auto&         earg = eargs[i];

      if (!nvMolKit::DGeomHelpers::prepareEmbedderArgs(*mol, paramsCopy, earg)) {
        throw std::runtime_error("Failed to prepare ETKDG parameters for molecule");
      }

      // Set dimensionality to 4D for ETKDG
      earg.dim = 4;
    } catch (...) {
      prepareExceptionRegistry.store(std::current_exception());
    }
  }
  prepareExceptionRegistry.rethrow();

  // Set max iterations if not specified
  const std::vector<int> maxIterationsPerMol = maxIterations == -1 ?
                                                 calculateMaxIterations(sortedMols, paramsCopy.maxIterations) :
                                                 std::vector<int>(sortedMols.size(), maxIterations);
  coordsRange.pop();

  // Initialize failures structure if needed (outer vector is per stage, inner is per conformer)
  if (failures != nullptr) {
    failures->clear();
  }

  // Create mutex for thread-safe conformer updates and failure tracking
  std::mutex                conformer_mutex;
  std::mutex                failure_mutex;
  std::vector<ScopedStream> streamsPerThread;
  std::vector<int>          devicesPerThread;

  // Set up GPU IDs to use - default to all available GPUs if not specified
  std::vector<int> gpuIdsToUse = hardwareOptions.gpuIds;
  if (gpuIdsToUse.empty()) {
    const int numDevices = countCudaDevices();
    gpuIdsToUse.reserve(numDevices);
    for (int i = 0; i < numDevices; ++i) {
      gpuIdsToUse.push_back(i);
    }
  }

  // Resolve target GPU for device-output mode.
  if (deviceOutput) {
    if (targetGpu < 0) {
      targetGpu = gpuIdsToUse.empty() ? 0 : gpuIdsToUse.front();
    }
    if (std::find(gpuIdsToUse.begin(), gpuIdsToUse.end(), targetGpu) == gpuIdsToUse.end()) {
      throw std::invalid_argument(
        "targetGpu " + std::to_string(targetGpu) +
        " is not in the configured set of execution GPUs; pass it via hardwareOptions.gpuIds first.");
    }
  }

  // Assign streams to the specified GPU devices
  const int numThreadsGpuBatching = effectivebatchesPerGpu * static_cast<int>(gpuIdsToUse.size());
  for (int i = 0; i < numThreadsGpuBatching; ++i) {
    const int        deviceId = gpuIdsToUse[i % gpuIdsToUse.size()];
    const WithDevice dev(deviceId);
    streamsPerThread.emplace_back();
    devicesPerThread.push_back(deviceId);
  }

  // Per-thread device-output collectors (only used in DEVICE mode).
  std::vector<detail::DeviceCoordCollector> collectorsPerThread;
  detail::DeviceCoordCollectorCap           collectorsCap;
  if (deviceOutput) {
    collectorsPerThread.resize(static_cast<size_t>(numThreadsGpuBatching));
    for (int i = 0; i < numThreadsGpuBatching; ++i) {
      auto& collector  = collectorsPerThread[static_cast<size_t>(i)];
      collector.gpuId  = devicesPerThread[static_cast<size_t>(i)];
      collector.stream = streamsPerThread[static_cast<size_t>(i)].stream();
      collector.positions.setStream(collector.stream);
    }
    collectorsCap.maxConformersPerMol = confsPerMolecule;
  }

  // Work with original unique molecules, not the duplicated ones
  const size_t numUniqueMols      = sortedMols.size();
  const int    effectiveBatchSize = (batchSize <= 0) ? static_cast<int>(numUniqueMols) : batchSize;

  // Create result tracker for work dispatch
  detail::Scheduler Scheduler(confsPerMolecule, maxIterationsPerMol);

  // Shared completion flag
  std::atomic<bool> workComplete{false};
  std::atomic<bool> allFinished{false};

  std::unordered_map<const RDKit::ROMol*, std::vector<std::unique_ptr<Conformer>>> conformers;

  // Process molecules using Scheduler dispatch in parallel
  detail::OpenMPExceptionRegistry dispatchExceptionRegistry;
#pragma omp parallel num_threads(numThreadsGpuBatching) default(shared)
  {
    try {
      cudaStream_t     streamPtr = streamsPerThread[omp_get_thread_num()].stream();
      const int        deviceId  = devicesPerThread[omp_get_thread_num()];
      const WithDevice dev(deviceId);
      // The minimizer's working precision is fixed for the thread; minimize stages are built against it.
      std::variant<std::unique_ptr<BfgsBatchMinimizer>, std::unique_ptr<BfgsBatchMinimizerSingle>> minimizer;
      if (usesSinglePrecision(precision)) {
        minimizer = std::make_unique<BfgsBatchMinimizerSingle>(4,  // dataDim for ETKDG (4D distance geometry)
                                                               DebugLevel::NONE,
                                                               true,  // scaleGrads
                                                               streamPtr,
                                                               backend);
      } else {
        minimizer = std::make_unique<BfgsBatchMinimizer>(4,  // dataDim for ETKDG (4D distance geometry)
                                                         DebugLevel::NONE,
                                                         true,  // scaleGrads
                                                         streamPtr,
                                                         backend);
      }
      std::unordered_map<const RDKit::ROMol*, nvMolKit::DistGeom::EnergyForceContribsHost>   dgCache;
      std::unordered_map<const RDKit::ROMol*, nvMolKit::DistGeom::Energy3DForceContribsHost> etkCache;
      std::unordered_map<const RDKit::ROMol*, nvMolKit::DistGeom::AllInOneForceContribsHost> aioCache;
      std::unordered_map<const RDKit::ROMol*, detail::KTermCheckTerms>                       kTermCache;
      // Pinned reusable buffers for common copies.
      PinnedHostVector<double>                                                               positionsScratch;
      PinnedHostVector<uint8_t>                                                              activeScratch;
      PinnedHostVector<int16_t>                                                              failuresScratch;
      detail::ETKDGDriver                                                                    driver;

      while (!workComplete.load()) {
        // Dispatch work for this thread
        std::vector<int>       attemptIds;
        std::vector<int>       molIds              = Scheduler.dispatch(effectiveBatchSize, &attemptIds);
        // Writeback keeps the lowest successful attempt IDs per molecule; the coord-gen stage consumes its own copy.
        const std::vector<int> writebackAttemptIds = attemptIds;

        if (molIds.empty()) {
          workComplete.store(true);
          // Work may be complete due to all passes, or if we've hit the maximum iteration count.
          // In the latter case, we still need to finish outstanding runs.
          if (Scheduler.allFinished()) {
            allFinished.store(true);
          }
          break;
        }

        // Create batch of molecules and eargs for the dispatched work
        std::vector<RDKit::ROMol*>     batchMolsWithConfs;
        std::vector<detail::EmbedArgs> batchEargs;
        std::vector<int>               coordinateDimensions;

        batchMolsWithConfs.reserve(molIds.size());
        batchEargs.reserve(molIds.size());
        coordinateDimensions.reserve(molIds.size());

        for (const int molId : molIds) {
          // Use the original unique molecules and their prepared eargs
          batchMolsWithConfs.push_back(sortedMols[molId]);
          batchEargs.push_back(detail::cloneEmbedArgs(eargs[molId]));
          coordinateDimensions.push_back(eargs[molId].chiralCenters.empty() ? 3 : 4);
        }

        auto context = std::make_unique<detail::ETKDGContext>(streamPtr);
        detail::setStreams(*context, streamPtr);
        // Treat each conformer attempt as an individual molecule (confsPerMolecule = 1)
        detail::initETKDGContext(batchMolsWithConfs, *context, 1);

        ScopedNvtxRange                                  stageSetupRange("Setup ETKDG Stages");
        // Create stages in order
        std::vector<std::unique_ptr<detail::ETKDGStage>> stages;

        // Convert to const pointers for stages that require them
        const std::vector<const RDKit::ROMol*> constMolPtrs(batchMolsWithConfs.begin(), batchMolsWithConfs.end());

        if (paramsCopy.useRandomCoords) {
          stages.push_back(std::make_unique<detail::ETKDGCoordGenRDKitStage>(paramsCopy,
                                                                             constMolPtrs,
                                                                             batchEargs,
                                                                             positionsScratch,
                                                                             activeScratch,
                                                                             std::move(attemptIds),
                                                                             streamPtr));
        } else {
          stages.push_back(std::make_unique<detail::ETKDGCoordGenStage>(paramsCopy,
                                                                        batchEargs,
                                                                        dim,
                                                                        streamPtr,
                                                                        std::move(attemptIds),
                                                                        std::move(coordinateDimensions)));
        }

        detail::ETKDGFirstChiralCenterCheckStage* chiralStagePtr = nullptr;
#if RDKIT_AIO_ETKDG_API
        if (useAllInOneETKDG) {
          std::visit(
            [&](auto& typedMinimizer) {
              using Real = typename std::decay_t<decltype(*typedMinimizer)>::Scalar;
              stages.push_back(std::make_unique<detail::ETKDGAllInOneMinimizationStageT<Real>>(constMolPtrs,
                                                                                               batchEargs,
                                                                                               paramsCopy,
                                                                                               *context,
                                                                                               *typedMinimizer,
                                                                                               streamPtr,
                                                                                               &aioCache));
            },
            minimizer);
          if (paramsCopy.useBasicKnowledge) {
            stages.push_back(std::make_unique<detail::ETKDGKTermCheckStage>(constMolPtrs,
                                                                            batchEargs,
                                                                            *context,
                                                                            streamPtr,
                                                                            &kTermCache));
          }
          stages.push_back(std::make_unique<detail::ETKDGTetrahedralCheckStage>(*context, batchEargs, dim, streamPtr));
          if (paramsCopy.enforceChirality) {
            auto chiralStage =
              std::make_unique<detail::ETKDGFirstChiralCenterCheckStage>(*context, batchEargs, dim, streamPtr);
            chiralStagePtr = chiralStage.get();
            stages.push_back(std::move(chiralStage));
          }
        } else
#endif
        {
          // First minimize, then first round of chiral checks. The fourth-dimension stage reuses the first
          // stage's setup and is queued after the chiral checks.
          std::unique_ptr<detail::ETKDGStage> fourthDimMinStage;
          std::visit(
            [&](auto& typedMinimizer) {
              using Real         = typename std::decay_t<decltype(*typedMinimizer)>::Scalar;
              auto firstMinStage = std::make_unique<detail::DistGeomMinimizeStageT<Real>>(constMolPtrs,
                                                                                          batchEargs,
                                                                                          paramsCopy,
                                                                                          *context,
                                                                                          *typedMinimizer,
                                                                                          1.0,
                                                                                          0.1,
                                                                                          400,
                                                                                          true,
                                                                                          "First Minimization",
                                                                                          streamPtr,
                                                                                          &dgCache);
              fourthDimMinStage =
                std::make_unique<detail::DistGeomMinimizeWrapperStageT<Real>>(*firstMinStage,
                                                                              0.2,
                                                                              1.0,
                                                                              200,
                                                                              false,
                                                                              "Fourth Dimension Minimization");
              stages.push_back(std::move(firstMinStage));
            },
            minimizer);
          stages.push_back(std::make_unique<detail::ETKDGTetrahedralCheckStage>(*context, batchEargs, dim, streamPtr));
          // Only add first chiral check if enforceChirality is enabled
          if (paramsCopy.enforceChirality) {
            auto chiralStage =
              std::make_unique<detail::ETKDGFirstChiralCenterCheckStage>(*context, batchEargs, dim, streamPtr);
            chiralStagePtr = chiralStage.get();
            stages.push_back(std::move(chiralStage));
          }

          // Second + 3rd minimize, then double bond checks.
          stages.push_back(std::move(fourthDimMinStage));
          // (ET)(K)DG: Add experimental torsion minimization stage only if needed to match RDKit's logic.
          if (paramsCopy.useExpTorsionAnglePrefs || paramsCopy.useBasicKnowledge) {
            std::visit(
              [&](auto& typedMinimizer) {
                using Real = typename std::decay_t<decltype(*typedMinimizer)>::Scalar;
                stages.push_back(std::make_unique<detail::ETKMinimizationStageT<Real>>(constMolPtrs,
                                                                                       batchEargs,
                                                                                       paramsCopy,
                                                                                       *context,
                                                                                       *typedMinimizer,
                                                                                       streamPtr,
                                                                                       &etkCache));
              },
              minimizer);
          }
          // The legacy path performs this geometry check before the final chiral checks.
          stages.push_back(
            std::make_unique<detail::ETKDGDoubleBondGeometryCheckStage>(*context, batchEargs, dim, streamPtr));
        }

        if (paramsCopy.enforceChirality) {
          // The legacy path repeats the chiral center check after its later minimizations. The all-in-one path checks
          // it once, right after the tetrahedral check, as RDKit does. This is a pass-through, don't need to set the
          // stream.
          if (!useAllInOneETKDG) {
            stages.push_back(std::make_unique<detail::ETKDGFinalChiralCenterCheckStage>(*chiralStagePtr));
          }
          stages.push_back(
            std::make_unique<detail::ETKDGChiralDistMatrixCheckStage>(*context, batchEargs, dim, streamPtr));
          stages.push_back(
            std::make_unique<detail::ETKDGChiralCenterVolumeCheckStage>(*context, batchEargs, dim, streamPtr));
          stages.push_back(
            std::make_unique<detail::ETKDGDoubleBondStereoCheckStage>(*context, batchEargs, dim, streamPtr));
        }

#if RDKIT_AIO_ETKDG_API
        if (useAllInOneETKDG) {
          stages.push_back(std::make_unique<detail::ETKDGClashCheckStage>(batchEargs, streamPtr));
          stages.push_back(std::make_unique<detail::ETKDGDoubleBondGeometryCheckStage>(*context,
                                                                                       batchEargs,
                                                                                       dim,
                                                                                       streamPtr,
                                                                                       3e-3,
                                                                                       true));
        }
#endif

        // Writeback. In RDKIT_CONFORMERS mode we pack into the host conformers map; in DEVICE
        // mode we append the surviving conformers of this batch onto the thread-local
        // collector for later cross-GPU collection.
        if (deviceOutput) {
          auto&            collector = collectorsPerThread[static_cast<size_t>(omp_get_thread_num())];
          // molIds index into sortedMols; remap to original-input order for the user-visible
          // CSR output.
          std::vector<int> originalMolIds(molIds.size());
          for (size_t i = 0; i < molIds.size(); ++i) {
            originalMolIds[i] = sortedToOriginal[static_cast<size_t>(molIds[i])];
          }
          stages.push_back(std::make_unique<ETKDGCollectDeviceCoordsStage>(std::move(originalMolIds),
                                                                           writebackAttemptIds,
                                                                           dim,
                                                                           collectorsCap,
                                                                           collector));
        } else {
          stages.push_back(std::make_unique<detail::ETKDGUpdateConformersStage>(batchMolsWithConfs,
                                                                                batchEargs,
                                                                                conformers,
                                                                                positionsScratch,
                                                                                activeScratch,
                                                                                streamPtr,
                                                                                &conformer_mutex,
                                                                                confsPerMolecule,
                                                                                writebackAttemptIds));
        }

        // Create and run driver
        driver.reset(std::move(context), std::move(stages), debugMode, streamPtr, &allFinished);
        stageSetupRange.pop();

        ScopedNvtxRange runRange("ETKDG execute");
        driver.run(1);
        runRange.pop();
        // Get results and record them back to Scheduler
        const std::vector<int16_t> finishedOnIteration = driver.getFinishedOnIterations();
        Scheduler.record(molIds, finishedOnIteration);

        // Handle failures if requested
        if (failures != nullptr) {
          auto batchFailures = driver.getFailures(failuresScratch);

          const std::lock_guard<std::mutex> failureLock(failure_mutex);
          // Initialize failures structure on first batch (outer vector is per stage, inner per conformer)
          if (failures->empty() && !batchFailures.empty()) {
            failures->resize(batchFailures.size());
            for (size_t stageIdx = 0; stageIdx < batchFailures.size(); ++stageIdx) {
              (*failures)[stageIdx].resize(numUniqueMols * confsPerMolecule, 0);
            }
          }

          // Merge batch failures into main failures vector
          // Note: This is a simplified approach - we're mapping each batch result to a global conformer index
          // In a more sophisticated implementation, we'd need to track which specific conformer each attempt represents
          for (size_t stageIdx = 0; stageIdx < batchFailures.size(); ++stageIdx) {
            for (size_t batchIdx = 0; batchIdx < batchFailures[stageIdx].size() && batchIdx < molIds.size();
                 ++batchIdx) {
              // For now, we'll use a simple mapping - this may need refinement based on exact requirements
              const size_t globalConformerIdx = molIds[batchIdx] * confsPerMolecule;  // Simplified mapping
              if (globalConformerIdx < (*failures)[stageIdx].size()) {
                (*failures)[stageIdx][globalConformerIdx] += batchFailures[stageIdx][batchIdx];
              }
            }
          }
        }
      }
    } catch (...) {
      dispatchExceptionRegistry.store(std::current_exception());
      Scheduler.cancel();
      workComplete.store(true);
    }
  }
  dispatchExceptionRegistry.rethrow();

  if (deviceOutput) {
    // Gather the results on one GPU before pruning.
    auto result =
      detail::finalizeOnTarget(collectorsPerThread, targetGpu, static_cast<int>(mols.size()), confsPerMolecule);
    return detail::pruneDeviceConformers(std::move(result), mols, params);
  }

  detail::OpenMPExceptionRegistry updateExceptionRegistry;
#pragma omp parallel for num_threads(numThreads) default(none) schedule(dynamic) \
  shared(mols, conformers, params, updateExceptionRegistry)
  for (const auto& mol : mols) {
    try {
      auto iter = conformers.find(mol);
      if (iter != conformers.end()) {
        // Attempt-ID order, so RMS pruning sees conformers in a timing-independent order.
        std::stable_sort(iter->second.begin(), iter->second.end(), [](const auto& a, const auto& b) {
          return a->getId() < b->getId();
        });
        nvmolkit::addConformersToMoleculeWithPruning(*mol, iter->second, params);
      }
    } catch (...) {
      updateExceptionRegistry.store(std::current_exception());
    }
  }
  updateExceptionRegistry.rethrow();
  return std::nullopt;
}

}  // namespace nvMolKit
