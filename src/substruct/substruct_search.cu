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

#include <GraphMol/ROMol.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "src/substruct/gpu_executor.h"
#include "src/substruct/graph_labeler.cuh"
#include "src/substruct/minibatch_planner.h"
#include "src/substruct/molecules_device.cuh"
#include "src/substruct/pinned_buffer_pool.h"
#include "src/substruct/recursive_preprocessor.h"
#include "src/substruct/sm_shared_mem_config.cuh"
#include "src/substruct/substruct_algos.cuh"
#include "src/substruct/substruct_debug.h"
#include "src/substruct/substruct_kernels.h"
#include "src/substruct/substruct_launch_config.h"
#include "src/substruct/substruct_search.h"
#include "src/substruct/substruct_search_internal.h"
#include "src/utils/cuda_error_check.h"
#include "src/utils/gpu_executor_ring.h"
#include "src/utils/host_vector.h"
#include "src/utils/nvtx.h"
#include "src/utils/thread_safe_queue.h"

namespace nvMolKit {

namespace {

void runPipelinedSubstructSearch(const std::vector<const RDKit::ROMol*>& targets,
                                 const MoleculesHost&                    queriesHost,
                                 const MoleculesDevice&                  queriesDevice,
                                 const RecursivePatternPreprocessor&     recursivePreprocessor,
                                 const QueryPreprocessContext&           queryContext,
                                 SubstructSearchResults&                 results,
                                 SubstructAlgorithm                      algorithm,
                                 cudaStream_t                            stream,
                                 const SubstructSearchConfig&            config,
                                 int                                     effectivePreprocessingThreads,
                                 RDKitFallbackQueue*                     fallbackQueue,
                                 HasSubstructMatchResults*               boolResults           = nullptr,
                                 std::vector<int>*                       countResults          = nullptr,
                                 const PersistentDeviceTargets*          persistentTargets     = nullptr,
                                 SubstructSearchWorkspace*               workspace             = nullptr,
                                 const std::vector<int>*                 selectedTargetIndices = nullptr);

}  // anonymous namespace

// =============================================================================
// Pipelined Batch Processing Types (internal, but needs external linkage for forward decl)
// =============================================================================

struct PreparedMiniBatch {
  std::shared_ptr<MoleculesHost>    targetsHost;
  std::shared_ptr<std::vector<int>> targetOriginalIndices;
  std::shared_ptr<std::vector<int>> targetAtomCounts;
  ThreadWorkerContext               ctx;
  MiniBatchPlan                     plan;
  PinnedHostBuffer*                 pinnedBuffer            = nullptr;
  const MoleculesDevice*            persistentTargetsDevice = nullptr;
};

using PreparedBatchQueue = ThreadSafeQueue<std::unique_ptr<PreparedMiniBatch>>;

namespace {

/// Per-target atom counts of a packed target batch and the bounds that select its kernel templates.
struct TargetBatchShape {
  std::shared_ptr<std::vector<int>> atomCounts;
  int                               maxTargetAtoms  = 0;
  int                               maxBondsPerAtom = 0;
};

TargetBatchShape measureTargetBatch(const MoleculesHost& targetsHost, int numTargets) {
  TargetBatchShape shape;
  shape.atomCounts = std::make_shared<std::vector<int>>(static_cast<size_t>(numTargets));
  for (int targetIdx = 0; targetIdx < numTargets; ++targetIdx) {
    const int atomStart            = targetsHost.batchAtomStarts[targetIdx];
    const int atomEnd              = targetsHost.batchAtomStarts[targetIdx + 1];
    const int atomCount            = atomEnd - atomStart;
    (*shape.atomCounts)[targetIdx] = atomCount;
    shape.maxTargetAtoms           = std::max(shape.maxTargetAtoms, atomCount);
    for (int atomIdx = atomStart; atomIdx < atomEnd; ++atomIdx) {
      shape.maxBondsPerAtom =
        std::max(shape.maxBondsPerAtom, static_cast<int>(targetsHost.targetAtomBonds[atomIdx].degree));
    }
  }
  return shape;
}

/// Persistent targets are searched in place, so original index i is target i.
struct PersistentTargetMetadata {
  std::shared_ptr<std::vector<int>> originalIndices;
  TargetBatchShape                  shape;
};

PersistentTargetMetadata measurePersistentTargets(const MoleculesHost& targetsHost, int numTargets) {
  PersistentTargetMetadata metadata;
  metadata.originalIndices = std::make_shared<std::vector<int>>(static_cast<size_t>(numTargets));
  std::iota(metadata.originalIndices->begin(), metadata.originalIndices->end(), 0);
  metadata.shape = measureTargetBatch(targetsHost, numTargets);
  if (metadata.shape.maxTargetAtoms > kMaxTargetAtoms) {
    // Persistent targets skip the per-call RDKit fallback screen, so they must all fit the GPU path.
    throw std::invalid_argument("Persistent targets must have at most " + std::to_string(kMaxTargetAtoms) + " atoms");
  }
  return metadata;
}

/// Allocate a mini-batch whose worker context pairs numTargets targets of the given shape with every query.
std::unique_ptr<PreparedMiniBatch> makePreparedMiniBatch(PinnedHostBuffer*                        buffer,
                                                         const std::shared_ptr<std::vector<int>>& originalIndices,
                                                         const TargetBatchShape&                  shape,
                                                         int                                      numTargets,
                                                         const QueryPreprocessContext&            queryContext,
                                                         const SubstructSearchConfig&             config,
                                                         bool                                     countOnly) {
  auto batch                   = std::make_unique<PreparedMiniBatch>();
  batch->pinnedBuffer          = buffer;
  batch->targetOriginalIndices = originalIndices;
  batch->targetAtomCounts      = shape.atomCounts;

  batch->ctx.queryAtomCounts       = queryContext.queryAtomCounts.data();
  batch->ctx.queryPipelineDepths   = queryContext.queryPipelineDepths.data();
  batch->ctx.queryMaxDepths        = queryContext.queryMaxDepths.data();
  batch->ctx.queryHasPatterns      = queryContext.queryHasPatterns.data();
  batch->ctx.queryNeedsFallback    = queryContext.queryNeedsFallback.data();
  batch->ctx.targetAtomCounts      = shape.atomCounts.get();
  batch->ctx.targetOriginalIndices = originalIndices.get();
  batch->ctx.numTargets            = numTargets;
  batch->ctx.numQueries            = queryContext.numQueries;
  batch->ctx.maxTargetAtoms        = shape.maxTargetAtoms;
  batch->ctx.maxQueryAtoms         = queryContext.maxQueryAtoms;
  batch->ctx.maxBondsPerAtom       = shape.maxBondsPerAtom;
  batch->ctx.maxMatches            = config.maxMatches;
  batch->ctx.countOnly             = countOnly;
  batch->ctx.templateConfig        = selectTemplateConfig(std::max(shape.maxTargetAtoms, queryContext.maxQueryAtoms),
                                                   queryContext.maxQueryAtoms,
                                                   shape.maxBondsPerAtom);
  return batch;
}

}  // namespace

struct SubstructSearchWorkspace {
  explicit SubstructSearchWorkspace(int gpuDeviceId) : deviceId(gpuDeviceId) {}

  /// Pinned query atom counts lent to each search, avoiding a pinned allocation per call.
  PinnedHostVector<int> queryAtomCounts;
  /// Device query storage refilled by each search; its buffers only grow.
  MoleculesDevice       queriesDevice;

  /// Return recursive-pattern scratch to the device once a recursive query finishes.
  void releaseRecursiveScratch() {
    for (auto& executor : executors) {
      auto& scratch = executor->recursiveScratch;
      scratch.overflow.resize(0);
      scratch.labelMatrixBuffer.resize(0);
      scratch.intermediateBits.resize(0);
      scratch.patternEntries.resize(0);
    }
  }

  void ensureExecutors(int count) {
    while (static_cast<int>(executors.size()) < count) {
      auto executor = std::make_unique<GpuExecutor>(static_cast<int>(executors.size()), deviceId);
      executor->initializeForStream();
      executors.push_back(std::move(executor));
    }
  }

  int                                       deviceId;
  /// Held for the duration of a search: a workspace serves one search at a time.
  std::mutex                                inUse;
  std::vector<std::unique_ptr<GpuExecutor>> executors;
  PinnedHostBufferPool                      bufferPool;
};

struct PersistentDeviceTargets {
  std::vector<const RDKit::ROMol*> targets;
  const MoleculesHost*             host;
  const MoleculesDevice*           device;
  int                              deviceId;
  PersistentTargetMetadata         metadata;
};

// =============================================================================
// Pipelined Batch Processing Implementation
// =============================================================================

namespace {

/**
 * @brief Launch label matrix and match kernels for a subset of pairs.
 *
 * Data must already be copied to the consolidated device buffer before calling this function.
 */
void launchLabelAndMatch(int                        numPairsInGroup,
                         GpuExecutor&               executor,
                         const ThreadWorkerContext& ctx,
                         const MoleculesDevice&     targetsDevice,
                         const MoleculesDevice&     queriesDevice,
                         SubstructAlgorithm         algorithm,
                         cudaStream_t               stream,
                         int                        depthGroupIdx) {
  ScopedNvtxRange launchRange("launchLabelAndMatch depth=" + std::to_string(depthGroupIdx));

  if (numPairsInGroup == 0) {
    return;
  }

  const int* globalPairIndicesDev     = executor.consolidatedBuffer.matchGlobalPairIndices(depthGroupIdx);
  const int* miniBatchLocalIndicesDev = executor.consolidatedBuffer.matchBatchLocalIndices(depthGroupIdx);

  launchLabelMatrixKernel(ctx.templateConfig,
                          targetsDevice.view<MoleculeType::Target>(),
                          queriesDevice.view<MoleculeType::Query>(),
                          globalPairIndicesDev,
                          numPairsInGroup,
                          ctx.numQueries,
                          executor.deviceResults.labelMatrixBuffer(),
                          executor.deviceResults.recursiveMatchBits(),
                          executor.deviceResults.maxTargetAtoms(),
                          miniBatchLocalIndicesDev,
                          stream);

  launchSubstructMatchKernel(ctx.templateConfig,
                             algorithm,
                             targetsDevice.view<MoleculeType::Target>(),
                             queriesDevice.view<MoleculeType::Query>(),
                             executor.deviceResults,
                             globalPairIndicesDev,
                             numPairsInGroup,
                             ctx.numQueries,
                             miniBatchLocalIndicesDev,
                             nullptr,
                             stream);
}

void uploadAndLaunchMiniBatch(GpuExecutor&                        executor,
                              const ThreadWorkerContext&          ctx,
                              const MoleculesDevice&              targetsDevice,
                              const MoleculesDevice&              queriesDevice,
                              const RecursivePatternPreprocessor& recursivePreprocessor,
                              SubstructAlgorithm                  algorithm) {
  ScopedNvtxRange uploadRange("uploadAndLaunchMiniBatch");

  // DFS keeps all per-pair state lane-local, so only GSI needs the ping-pong
  // partial-match overflow slab.
  cudaStream_t executorStream     = executor.stream();
  const int    numBuffersPerBlock = (algorithm == SubstructAlgorithm::GSI) ? 2 : 0;

  if (executor.plan.maxPipelineDepthInMiniBatch == 0) {
    ScopedNvtxRange nonRecursiveRange("Non-recursive path");

    const int maxMatchesToFind = ctx.maxMatches > 0 ? ctx.maxMatches : -1;
    executor.deviceResults.allocateMiniBatch(executor.plan.numPairsInMiniBatch,
                                             executor.consolidatedBuffer.miniBatchPairMatchStarts(),
                                             executor.plan.totalMatchIndices,
                                             ctx.numQueries,
                                             ctx.maxTargetAtoms,
                                             numBuffersPerBlock,
                                             maxMatchesToFind,
                                             ctx.countOnly);
    executor.deviceResults.setQueryAtomCounts(ctx.queryAtomCounts, ctx.numQueries);
    executor.deviceResults.zeroOverflowFlags();

    launchLabelMatrixKernel(ctx.templateConfig,
                            targetsDevice.view<MoleculeType::Target>(),
                            queriesDevice.view<MoleculeType::Query>(),
                            executor.consolidatedBuffer.pairIndices(),
                            executor.plan.numPairsInMiniBatch,
                            ctx.numQueries,
                            executor.deviceResults.labelMatrixBuffer(),
                            nullptr,
                            executor.deviceResults.maxTargetAtoms(),
                            nullptr,
                            executorStream);

    launchSubstructMatchKernel(ctx.templateConfig,
                               algorithm,
                               targetsDevice.view<MoleculeType::Target>(),
                               queriesDevice.view<MoleculeType::Query>(),
                               executor.deviceResults,
                               executor.consolidatedBuffer.pairIndices(),
                               executor.plan.numPairsInMiniBatch,
                               ctx.numQueries,
                               nullptr,
                               nullptr,
                               executorStream);
    return;
  }

  ScopedNvtxRange multiStreamRange("Multi-stream recursive pipeline");

  cudaStream_t recursiveStream = executor.recursiveStream.stream();

  const int maxMatchesToFind = ctx.maxMatches > 0 ? ctx.maxMatches : -1;
  executor.deviceResults.allocateMiniBatch(executor.plan.numPairsInMiniBatch,
                                           executor.consolidatedBuffer.miniBatchPairMatchStarts(),
                                           executor.plan.totalMatchIndices,
                                           ctx.numQueries,
                                           ctx.maxTargetAtoms,
                                           numBuffersPerBlock,
                                           maxMatchesToFind,
                                           ctx.countOnly);
  executor.deviceResults.setQueryAtomCounts(ctx.queryAtomCounts, ctx.numQueries);
  executor.deviceResults.zeroOverflowFlags();

  cudaCheckError(cudaEventRecord(executor.allocDoneEvent.event(), executorStream));

  ScopedNvtxRange waitAllocRange("Wait: recursiveStream waits for alloc");
  cudaCheckError(cudaStreamWaitEvent(recursiveStream, executor.allocDoneEvent.event(), 0));
  waitAllocRange.pop();

  std::array<cudaEvent_t, kMaxSmartsNestingDepth> depthEventPtrs;
  for (int i = 0; i < kMaxSmartsNestingDepth; ++i) {
    depthEventPtrs[i] = executor.depthEvents[i].event();
  }

  ScopedNvtxRange preprocRange("launchRecursivePaintKernels (recursiveStream)");
  recursivePreprocessor.preprocessMiniBatch(ctx.templateConfig,
                                            targetsDevice,
                                            executor.deviceResults,
                                            ctx.numQueries,
                                            executor.plan.miniBatchPairOffset,
                                            executor.plan.numPairsInMiniBatch,
                                            algorithm,
                                            recursiveStream,
                                            executor.recursiveScratch,
                                            *executor.plan.patternsAtDepth,
                                            executor.plan.recursiveMaxDepth,
                                            executor.plan.firstTargetInMiniBatch,
                                            executor.plan.numTargetsInMiniBatch,
                                            depthEventPtrs.data(),
                                            kMaxSmartsNestingDepth);
  preprocRange.pop();

  ScopedNvtxRange depth0Range("Match depth-0 pairs (executorStream)");
  launchLabelAndMatch(executor.plan.matchPairsCounts[0],
                      executor,
                      ctx,
                      targetsDevice,
                      queriesDevice,
                      algorithm,
                      executorStream,
                      0);
  depth0Range.pop();

  cudaStream_t postStream = executor.postRecursionStream.stream();
  cudaCheckError(cudaStreamWaitEvent(postStream, executor.allocDoneEvent.event(), 0));

  for (int depth = 1; depth <= executor.plan.maxPipelineDepthInMiniBatch; ++depth) {
    ScopedNvtxRange depthRange("Match depth-" + std::to_string(depth) + " pairs (postRecursionStream)");

    ScopedNvtxRange waitRange("Wait: postRecursionStream waits for depth event");
    cudaCheckError(cudaStreamWaitEvent(postStream, depthEventPtrs[depth - 1], 0));
    waitRange.pop();

    launchLabelAndMatch(executor.plan.matchPairsCounts[depth],
                        executor,
                        ctx,
                        targetsDevice,
                        queriesDevice,
                        algorithm,
                        postStream,
                        depth);
  }
  cudaCheckError(cudaEventRecord(executor.postRecursionDoneEvent.event(), postStream));

  cudaCheckError(cudaEventRecord(executor.recursiveDoneEvent.event(), recursiveStream));
  cudaCheckError(cudaStreamWaitEvent(executorStream, executor.recursiveDoneEvent.event(), 0));
  cudaCheckError(cudaStreamWaitEvent(executorStream, executor.postRecursionDoneEvent.event(), 0));
}

constexpr int kMaxExecutorsPerRunner = 8;

void applyPreparedMiniBatch(GpuExecutor& executor, PreparedMiniBatch& batch) {
  executor.applyMiniBatchPlan(std::move(batch.plan));
}

template <typename InitiateCopyFunc, typename AccumulateFunc>
void runnerWorkerPipeline(int                                 workerIdx,
                          const MoleculesDevice&              queriesDevice,
                          const RecursivePatternPreprocessor& recursivePreprocessor,
                          SubstructAlgorithm                  algorithm,
                          int                                 deviceId,
                          std::vector<GpuExecutor*>           executors,
                          PreparedBatchQueue&                 batchQueue,
                          PinnedHostBufferPool&               bufferPool,
                          InitiateCopyFunc&&                  initiateCopy,
                          AccumulateFunc&&                    accumulate,
                          RDKitFallbackQueue*                 fallbackQueue,
                          std::atomic<bool>&                  pipelineAbort,
                          std::exception_ptr&                 exceptionPtr) {
  try {
    FallbackQueueProducerGuard producerGuard(fallbackQueue);
    ScopedNvtxRange            workerRange("runnerWorkerPipeline " + std::to_string(workerIdx) + " GPU" +
                                std::to_string(deviceId));
    const WithDevice           setDevice(deviceId);

    auto drainBatch = [&](GpuExecutor& oldest, std::unique_ptr<PreparedMiniBatch>& batch) {
      ScopedNvtxRange waitRange("Wait for D2H copy", NvtxColor::kRed);
      cudaCheckError(cudaEventSynchronize(oldest.copyDoneEvent.event()));
      waitRange.pop();

      ScopedNvtxRange accumRange("Accumulate mini-batch");
      accumulate(oldest, batch->ctx, *batch->pinnedBuffer);
      accumRange.pop();

      bufferPool.release(batch->pinnedBuffer);
    };

    auto launchBatch = [&](GpuExecutor& executor, std::unique_ptr<PreparedMiniBatch>& batch) {
      applyPreparedMiniBatch(executor, *batch);
      executor.recursiveScratch.setPinnedBuffer(batch->pinnedBuffer->patternsAtDepthHost,
                                                static_cast<int>(batch->pinnedBuffer->patternsAtDepthHost[0].size()));

      executor.consolidatedBuffer.allocate(batch->pinnedBuffer->consolidated.maxBatchSize, executor.stream());
      executor.consolidatedBuffer.copyFromHost(*batch->pinnedBuffer, executor.stream());

      const MoleculesDevice* targetsDevice = batch->persistentTargetsDevice;
      if (targetsDevice == nullptr) {
        executor.targetsDevice.copyFromHost(*batch->targetsHost, executor.stream());
        cudaCheckError(cudaEventRecord(executor.targetsReadyEvent.event(), executor.stream()));
        cudaCheckError(cudaStreamWaitEvent(executor.recursiveStream.stream(), executor.targetsReadyEvent.event(), 0));
        cudaCheckError(
          cudaStreamWaitEvent(executor.postRecursionStream.stream(), executor.targetsReadyEvent.event(), 0));
        targetsDevice = &executor.targetsDevice;
      }

      ScopedNvtxRange launchRange("GPU launch prepared batch");
      uploadAndLaunchMiniBatch(executor, batch->ctx, *targetsDevice, queriesDevice, recursivePreprocessor, algorithm);
      initiateCopy(executor, *batch->pinnedBuffer);
      launchRange.pop();
    };

    runQueuedExecutorRing(executors, batchQueue, launchBatch, drainBatch);
  } catch (...) {
    exceptionPtr = std::current_exception();
    pipelineAbort.store(true, std::memory_order_release);
    batchQueue.close();
    bufferPool.shutdown();
  }
}

/**
 * @brief Unified worker pipeline that handles all result modes.
 *
 * Exactly one of results/boolResults/countResults should be non-null.
 */
void runnerWorkerPipelineUnified(int                                 workerIdx,
                                 const MoleculesDevice&              queriesDevice,
                                 const RecursivePatternPreprocessor& recursivePreprocessor,
                                 SubstructSearchResults*             results,
                                 HasSubstructMatchResults*           boolResults,
                                 std::vector<int>*                   countResults,
                                 std::mutex&                         resultsMutex,
                                 SubstructAlgorithm                  algorithm,
                                 int                                 deviceId,
                                 std::vector<GpuExecutor*>           executors,
                                 PreparedBatchQueue&                 batchQueue,
                                 PinnedHostBufferPool&               bufferPool,
                                 RDKitFallbackQueue*                 fallbackQueue,
                                 std::atomic<bool>&                  pipelineAbort,
                                 std::exception_ptr&                 exceptionPtr) {
  const bool countsOnly = (boolResults != nullptr) || (countResults != nullptr);

  auto initiateCopy = [countsOnly](GpuExecutor& executor, const PinnedHostBuffer& hostBuffer) {
    if (countsOnly) {
      initiateCountsOnlyCopyToHost(executor, hostBuffer);
    } else {
      initiateResultsCopyToHost(executor, hostBuffer);
    }
  };

  auto accumulate = [&](GpuExecutor& executor, const ThreadWorkerContext& ctx, const PinnedHostBuffer& hostBuffer) {
    if (boolResults) {
      accumulateMiniBatchResultsBoolean(executor, ctx, *boolResults, resultsMutex, hostBuffer, fallbackQueue);
    } else if (countResults) {
      accumulateMiniBatchResultsCounts(executor, ctx, *countResults, resultsMutex, hostBuffer, fallbackQueue);
    } else {
      accumulateMiniBatchResults(executor, ctx, *results, resultsMutex, hostBuffer, fallbackQueue);
    }
  };

  runnerWorkerPipeline(workerIdx,
                       queriesDevice,
                       recursivePreprocessor,
                       algorithm,
                       deviceId,
                       std::move(executors),
                       batchQueue,
                       bufferPool,
                       initiateCopy,
                       accumulate,
                       fallbackQueue,
                       pipelineAbort,
                       exceptionPtr);
}

void runGpuCoordinator(int                                 deviceId,
                       int                                 startWorkerIdx,
                       int                                 numWorkersThisGpu,
                       int                                 executorsPerRunner,
                       int                                 currentDevice,
                       const MoleculesHost&                queriesHost,
                       const MoleculesDevice&              queriesDevice,
                       const RecursivePatternPreprocessor& recursivePreprocessor,
                       SubstructSearchResults&             results,
                       std::mutex&                         resultsMutex,
                       SubstructAlgorithm                  algorithm,
                       PreparedBatchQueue&                 batchQueue,
                       PinnedHostBufferPool&               bufferPool,
                       RDKitFallbackQueue*                 fallbackQueue,
                       HasSubstructMatchResults*           boolResults,
                       std::vector<int>*                   countResults,
                       std::vector<std::exception_ptr>&    exceptions,
                       std::atomic<bool>&                  pipelineAbort,
                       SubstructSearchWorkspace*           workspace) {
  try {
    ScopedNvtxRange  coordRange("GPU" + std::to_string(deviceId) + " coordinator (pipeline)");
    const WithDevice setDevice(deviceId);

    const int numExecutorsThisGpu = numWorkersThisGpu * executorsPerRunner;

    std::vector<std::unique_ptr<GpuExecutor>> ownedExecutors;
    std::vector<GpuExecutor*>                 executors;
    executors.reserve(static_cast<size_t>(numExecutorsThisGpu));
    if (workspace != nullptr) {
      if (workspace->deviceId != deviceId || static_cast<int>(workspace->executors.size()) < numExecutorsThisGpu) {
        throw std::logic_error("Search workspace does not match the coordinator");
      }
      for (int i = 0; i < numExecutorsThisGpu; ++i) {
        executors.push_back(workspace->executors[static_cast<size_t>(i)].get());
      }
    } else {
      ownedExecutors.reserve(static_cast<size_t>(numExecutorsThisGpu));
      for (int i = 0; i < numExecutorsThisGpu; ++i) {
        auto executor = std::make_unique<GpuExecutor>(startWorkerIdx * executorsPerRunner + i, deviceId);
        executor->initializeForStream();
        executors.push_back(executor.get());
        ownedExecutors.push_back(std::move(executor));
      }
    }

    std::unique_ptr<MoleculesDevice>              localQueries;
    std::unique_ptr<RecursivePatternPreprocessor> localPreprocessor;

    const MoleculesDevice*              queriesPtr      = &queriesDevice;
    const RecursivePatternPreprocessor* preprocessorPtr = &recursivePreprocessor;

    if (deviceId != currentDevice) {
      // Use an explicit stream handle: a null stream means the legacy default stream inside host-compiled
      // MoleculesDevice but the per-thread default stream here.
      localQueries = std::make_unique<MoleculesDevice>(cudaStreamPerThread);
      localQueries->copyFromHost(queriesHost);
      localPreprocessor = std::make_unique<RecursivePatternPreprocessor>();
      localPreprocessor->buildPatterns(queriesHost);
      localPreprocessor->syncToDevice(cudaStreamPerThread);

      // The workers use independent non-blocking streams, so fully publish the
      // secondary-device queries and patterns before any worker can consume them.
      cudaCheckError(cudaStreamSynchronize(cudaStreamPerThread));

      queriesPtr      = localQueries.get();
      preprocessorPtr = localPreprocessor.get();
    }

    std::vector<std::thread> workers;
    workers.reserve(numWorkersThisGpu);
    for (int w = 0; w < numWorkersThisGpu; ++w) {
      const int                 globalIdx = startWorkerIdx + w;
      std::vector<GpuExecutor*> workerExecutors;
      workerExecutors.reserve(executorsPerRunner);
      for (int s = 0; s < executorsPerRunner; ++s) {
        workerExecutors.push_back(executors[static_cast<size_t>(w * executorsPerRunner + s)]);
      }

      auto workerLoop = [&, globalIdx, workerExecutors]() mutable {
        runnerWorkerPipelineUnified(globalIdx,
                                    std::cref(*queriesPtr),
                                    std::cref(*preprocessorPtr),
                                    boolResults ? nullptr : (countResults ? nullptr : &results),
                                    boolResults,
                                    countResults,
                                    std::ref(resultsMutex),
                                    algorithm,
                                    deviceId,
                                    std::move(workerExecutors),
                                    std::ref(batchQueue),
                                    std::ref(bufferPool),
                                    fallbackQueue,
                                    std::ref(pipelineAbort),
                                    std::ref(exceptions[globalIdx]));
      };

      workers.emplace_back(workerLoop);
    }

    for (auto& worker : workers) {
      worker.join();
    }
  } catch (...) {
    exceptions[startWorkerIdx] = std::current_exception();
    pipelineAbort.store(true, std::memory_order_release);
    batchQueue.close();
    bufferPool.shutdown();
  }
}

}  // namespace

// =============================================================================
// Main API
// =============================================================================

namespace {

/// Executors each runner thread drives: 3 for a lone runner, 2 otherwise, unless configured.
int resolveExecutorsPerRunner(int configured, int numRunners) {
  if (configured == -1) {
    return numRunners == 1 ? 3 : 2;
  }
  if (configured < 1 || configured > kMaxExecutorsPerRunner) {
    throw std::invalid_argument("executorsPerRunner must be -1 (auto) or between 1 and " +
                                std::to_string(kMaxExecutorsPerRunner));
  }
  return configured;
}

void runPipelinedSubstructSearch(const std::vector<const RDKit::ROMol*>& targets,
                                 const MoleculesHost&                    queriesHost,
                                 const MoleculesDevice&                  queriesDevice,
                                 const RecursivePatternPreprocessor&     recursivePreprocessor,
                                 const QueryPreprocessContext&           queryContext,
                                 SubstructSearchResults&                 results,
                                 SubstructAlgorithm                      algorithm,
                                 cudaStream_t                            stream,
                                 const SubstructSearchConfig&            config,
                                 int                                     effectivePreprocessingThreads,
                                 RDKitFallbackQueue*                     fallbackQueue,
                                 HasSubstructMatchResults*               boolResults,
                                 std::vector<int>*                       countResults,
                                 const PersistentDeviceTargets*          persistentTargets,
                                 SubstructSearchWorkspace*               workspace,
                                 const std::vector<int>*                 selectedTargetIndices) {
  (void)stream;
  const bool      countOnly  = (boolResults != nullptr) || (countResults != nullptr);
  const char*     rangeLabel = boolResults ?
                                 "runPipelinedHasSubstructMatch" :
                                 (countResults ? "runPipelinedCountSubstructMatches" : "runPipelinedSubstructSearch");
  ScopedNvtxRange e2eRange(rangeLabel);

  const int numTargets = static_cast<int>(targets.size());
  const int numQueries = queryContext.numQueries;
  // Selected targets pair with a single query, so each selected target is one pair of work.
  const int numWorkTargets =
    selectedTargetIndices == nullptr ? numTargets : static_cast<int>(selectedTargetIndices->size());
  const LeafSubpatterns& leafSubpatterns = recursivePreprocessor.leafSubpatterns();
  if (numTargets == 0 || numQueries == 0 || numWorkTargets == 0) {
    return;
  }

  // Determine GPU list: empty gpuIds = current device only
  std::vector<int> gpuIds        = config.gpuIds;
  int              currentDevice = 0;
  cudaCheckError(cudaGetDevice(&currentDevice));
  if (gpuIds.empty()) {
    gpuIds.push_back(currentDevice);
  }
  const int numGpus = static_cast<int>(gpuIds.size());
  if (workspace != nullptr && (numGpus != 1 || workspace->deviceId != gpuIds.front())) {
    throw std::invalid_argument("A search workspace is bound to exactly one configured GPU");
  }

  // Determine runner counts (per GPU, possibly limited by target count).
  const int runnersPerGpu = std::max(1, config.workerThreads);
  int       numRunners    = runnersPerGpu * numGpus;
  if (numRunners > numWorkTargets) {
    numRunners = numWorkTargets;
  }
  if (numRunners == 0) {
    return;
  }

  const int executorsPerRunner = resolveExecutorsPerRunner(config.executorsPerRunner, numRunners);

  std::vector<int> workersPerGpu(numGpus, numRunners / numGpus);
  for (int i = 0; i < numRunners % numGpus; ++i) {
    workersPerGpu[i]++;
  }

  // Precompute max patterns per depth across all queries for pinned buffer sizing.
  int maxPatternsPerDepth = 256;
  for (int d = 0; d <= kMaxSmartsNestingDepth; ++d) {
    int patternsAtThisDepth = 0;
    for (size_t q = 0; q < leafSubpatterns.perQueryPatterns.size(); ++q) {
      patternsAtThisDepth += static_cast<int>(leafSubpatterns.perQueryPatterns[q][d].size());
    }
    maxPatternsPerDepth = std::max(maxPatternsPerDepth, patternsAtThisDepth);
  }

  const int targetsPerBatch  = std::max(1, config.batchSize / numQueries);
  const int maxPairsPerBatch = std::max(1, config.batchSize);

  size_t maxMatchIndicesPerMiniBatch;
  if (countOnly) {
    maxMatchIndicesPerMiniBatch = 0;
  } else if (config.maxMatches > 0) {
    maxMatchIndicesPerMiniBatch =
      static_cast<size_t>(maxPairsPerBatch) * config.maxMatches * queryContext.maxQueryAtoms;
  } else {
    maxMatchIndicesPerMiniBatch = static_cast<size_t>(maxPairsPerBatch) * kMaxTargetAtoms * queryContext.maxQueryAtoms;
  }

  const int    poolSize = std::max(1, effectivePreprocessingThreads) * 2;
  const size_t perBufferSize =
    computePinnedHostBufferBytes(maxPairsPerBatch, maxMatchIndicesPerMiniBatch, maxPatternsPerDepth);
  const size_t totalPinnedBytes = static_cast<size_t>(poolSize) * perBufferSize;

  const long   pages      = sysconf(_SC_PHYS_PAGES);
  const long   pageSize   = sysconf(_SC_PAGE_SIZE);
  const size_t systemRam  = static_cast<size_t>(pages) * static_cast<size_t>(pageSize);
  const size_t maxAllowed = systemRam / 4;
  if (totalPinnedBytes > maxAllowed) {
    throw std::runtime_error("Substructure search would require " + std::to_string(totalPinnedBytes / (1024 * 1024)) +
                             " MB of pinned memory, exceeding 1/4 of system RAM (" +
                             std::to_string(maxAllowed / (1024 * 1024)) +
                             " MB). "
                             "Reduce workerThreads, executorsPerRunner, or batchSize.");
  }
  // Per-pair match offsets within a mini-batch are 32-bit.
  if (maxMatchIndicesPerMiniBatch > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Substructure search would require " + std::to_string(maxMatchIndicesPerMiniBatch) +
                             " match index slots per mini-batch, exceeding the maximum of " +
                             std::to_string(std::numeric_limits<int>::max()) + ". Reduce batchSize or maxMatches.");
  }

  PinnedHostBufferPool  localBufferPool;
  PinnedHostBufferPool& bufferPool = workspace != nullptr ? workspace->bufferPool : localBufferPool;
  bufferPool.prepare(poolSize, maxPairsPerBatch, maxMatchIndicesPerMiniBatch, maxPatternsPerDepth);
  if (workspace != nullptr) {
    workspace->ensureExecutors(numRunners * executorsPerRunner);
  }

  MiniBatchPlanner planner;

  PreparedBatchQueue batchQueue;
  std::atomic<int>   nextTargetIdx{0};
  std::atomic<bool>  pipelineAbort{false};

  // Use the fallback queue's mutex if available (ensures GPU batch accumulation
  // and fallback processing use the same mutex to avoid race conditions)
  std::mutex  localResultsMutex;
  std::mutex& resultsMutex = fallbackQueue ? fallbackQueue->getResultsMutex() : localResultsMutex;

  std::vector<std::exception_ptr> exceptions(numRunners);
  std::vector<std::exception_ptr> preprocessExceptions(effectivePreprocessingThreads);

  ScopedNvtxRange          launchRange("CPU: Launch GPU coordinators (pipeline)");
  std::vector<std::thread> gpuThreads;
  gpuThreads.reserve(numGpus);

  int workerIdOffset = 0;
  for (int g = 0; g < numGpus; ++g) {
    const int numWorkersThisGpu = workersPerGpu[g];
    if (numWorkersThisGpu == 0) {
      continue;
    }

    const int deviceId       = gpuIds[g];
    const int startWorkerIdx = workerIdOffset;
    workerIdOffset += numWorkersThisGpu;

    gpuThreads.emplace_back([=,
                             &batchQueue,
                             &bufferPool,
                             &queriesHost,
                             &queriesDevice,
                             &recursivePreprocessor,
                             &results,
                             &resultsMutex,
                             &exceptions,
                             &pipelineAbort]() mutable {
      runGpuCoordinator(deviceId,
                        startWorkerIdx,
                        numWorkersThisGpu,
                        executorsPerRunner,
                        currentDevice,
                        queriesHost,
                        queriesDevice,
                        recursivePreprocessor,
                        results,
                        resultsMutex,
                        algorithm,
                        batchQueue,
                        bufferPool,
                        fallbackQueue,
                        boolResults,
                        countResults,
                        exceptions,
                        pipelineAbort,
                        workspace);
    });
  }
  launchRange.pop();

  ScopedNvtxRange          preprocessRange("CPU: Preprocess micro-batches");
  std::vector<std::thread> preprocessThreads;
  preprocessThreads.reserve(effectivePreprocessingThreads);

  struct BufferReleaseGuard {
    PinnedHostBufferPool* pool   = nullptr;
    PinnedHostBuffer*     buffer = nullptr;
    ~BufferReleaseGuard() {
      if (pool && buffer) {
        pool->release(buffer);
      }
    }
    void release() { buffer = nullptr; }
  };

  for (int t = 0; t < effectivePreprocessingThreads; ++t) {
    preprocessThreads.emplace_back([&, t]() {
      try {
        ScopedNvtxRange threadRange("Preprocess thread " + std::to_string(t));

        if (persistentTargets != nullptr) {
          if (t != 0) {
            return;
          }
          const PersistentTargetMetadata* metadata = &persistentTargets->metadata;

          const int totalPairs = selectedTargetIndices == nullptr ? numTargets * numQueries : numWorkTargets;
          for (int pairOffset = 0; pairOffset < totalPairs; pairOffset += maxPairsPerBatch) {
            if (pipelineAbort.load(std::memory_order_acquire)) {
              break;
            }
            PinnedHostBuffer* buffer = bufferPool.acquire();
            if (buffer == nullptr) {
              break;
            }
            BufferReleaseGuard releaseGuard{&bufferPool, buffer};

            auto batch                     = makePreparedMiniBatch(buffer,
                                               metadata->originalIndices,
                                               metadata->shape,
                                               numTargets,
                                               queryContext,
                                               config,
                                               countOnly);
            batch->persistentTargetsDevice = persistentTargets->device;
            if (selectedTargetIndices == nullptr) {
              planner.prepareMiniBatch(batch->plan, *buffer, batch->ctx, leafSubpatterns, pairOffset, maxPairsPerBatch);
            } else {
              planner.prepareSelectedTargetsMiniBatch(batch->plan,
                                                      *buffer,
                                                      batch->ctx,
                                                      leafSubpatterns,
                                                      *selectedTargetIndices,
                                                      pairOffset,
                                                      maxPairsPerBatch);
            }
            releaseGuard.release();
            batchQueue.push(std::move(batch));
          }
          return;
        }

        std::vector<const RDKit::ROMol*> batchTargets;
        std::vector<int>                 batchOriginalIndices;
        std::vector<RDKitFallbackEntry>  fallbackEntries;
        batchTargets.reserve(static_cast<size_t>(targetsPerBatch));
        batchOriginalIndices.reserve(static_cast<size_t>(targetsPerBatch));

        while (true) {
          if (pipelineAbort.load(std::memory_order_acquire)) {
            break;
          }
          const int start = nextTargetIdx.fetch_add(targetsPerBatch, std::memory_order_relaxed);
          if (start >= numTargets) {
            break;
          }

          const int end = std::min(start + targetsPerBatch, numTargets);
          batchTargets.clear();
          batchOriginalIndices.clear();
          fallbackEntries.clear();

          for (int i = start; i < end; ++i) {
            const RDKit::ROMol* target        = targets[i];
            const unsigned int  atomCount     = target->getNumAtoms();
            const bool          needsFallback = (atomCount > kMaxTargetAtoms) || requiresRDKitFallback(target);
            if (needsFallback) {
              for (int q = 0; q < numQueries; ++q) {
                fallbackEntries.push_back({i, q});
              }
              continue;
            }
            batchTargets.push_back(target);
            batchOriginalIndices.push_back(i);
          }

          if (!fallbackEntries.empty() && fallbackQueue != nullptr) {
            fallbackQueue->enqueue(fallbackEntries);
          }

          if (batchTargets.empty()) {
            if (fallbackQueue != nullptr) {
              fallbackQueue->tryProcessOne();
            }
            continue;
          }

          MoleculesHost    targetsHost;
          std::vector<int> emptySortOrder;
          buildTargetBatchParallelInto(targetsHost, 1, batchTargets, emptySortOrder);

          auto sharedTargetsHost     = std::make_shared<MoleculesHost>(std::move(targetsHost));
          auto sharedOriginalIndices = std::make_shared<std::vector<int>>(std::move(batchOriginalIndices));
          batchOriginalIndices.clear();
          batchOriginalIndices.reserve(static_cast<size_t>(targetsPerBatch));

          const int              numBatchTargets = static_cast<int>(sharedOriginalIndices->size());
          const TargetBatchShape shape           = measureTargetBatch(*sharedTargetsHost, numBatchTargets);

          const int totalPairs = numBatchTargets * numQueries;
          for (int pairOffset = 0; pairOffset < totalPairs; pairOffset += maxPairsPerBatch) {
            if (pipelineAbort.load(std::memory_order_acquire)) {
              break;
            }
            PinnedHostBuffer* buffer = nullptr;
            {
              ScopedNvtxRange waitRange("Wait for pinned buffer", NvtxColor::kRed);
              buffer = bufferPool.acquire();
            }
            if (buffer == nullptr) {
              break;
            }
            BufferReleaseGuard innerReleaseGuard{&bufferPool, buffer};

            auto batch         = makePreparedMiniBatch(buffer,
                                               sharedOriginalIndices,
                                               shape,
                                               numBatchTargets,
                                               queryContext,
                                               config,
                                               countOnly);
            batch->targetsHost = sharedTargetsHost;
            planner.prepareMiniBatch(batch->plan, *buffer, batch->ctx, leafSubpatterns, pairOffset, maxPairsPerBatch);

            innerReleaseGuard.release();
            batchQueue.push(std::move(batch));
          }

          if (fallbackQueue != nullptr && fallbackQueue->hasWork()) {
            fallbackQueue->tryProcessOne();
          }
        }
      } catch (...) {
        preprocessExceptions[t] = std::current_exception();
        pipelineAbort.store(true, std::memory_order_release);
        batchQueue.close();
        bufferPool.shutdown();
      }
    });
  }

  for (auto& t : preprocessThreads) {
    t.join();
  }
  preprocessRange.pop();

  batchQueue.close();

  ScopedNvtxRange joinRange("CPU: Join GPU coordinators (pipeline)");
  for (auto& t : gpuThreads) {
    t.join();
  }
  joinRange.pop();

  for (const auto& ex : preprocessExceptions) {
    if (ex) {
      std::rethrow_exception(ex);
    }
  }

  for (const auto& ex : exceptions) {
    if (ex) {
      std::rethrow_exception(ex);
    }
  }

  cudaCheckError(cudaGetLastError());
}

}  // namespace

namespace {

/**
 * @brief Remove duplicate matches that differ only in atom enumeration order.
 *
 * Two matches are considered duplicates if they map query atoms to the same set
 * of target atoms, regardless of the ordering. For example, with query "CCC" on
 * cyclohexane, matches (0,1,2) and (2,1,0) would be considered duplicates since
 * they both involve target atoms {0,1,2}.
 *
 * This is a postprocessing step applied after all matches are collected. When maxMatches is positive, each
 * pair keeps at most that many unique matches.
 */
void uniquifyResults(SubstructSearchResults& results, const int maxMatches) {
  ScopedNvtxRange uniquifyRange("uniquifyResults");

  std::set<std::vector<int>>    seenSorted;
  std::vector<std::vector<int>> uniqueMatches;
  std::vector<int>              sortedMatch;

  for (auto& [pairIdx, matchList] : results.matches) {
    if (matchList.size() <= 1) {
      continue;
    }

    seenSorted.clear();
    uniqueMatches.clear();
    uniqueMatches.reserve(matchList.size());

    for (auto& match : matchList) {
      sortedMatch.assign(match.begin(), match.end());
      std::sort(sortedMatch.begin(), sortedMatch.end());

      if (seenSorted.insert(sortedMatch).second) {
        uniqueMatches.push_back(std::move(match));
      }
    }

    if (maxMatches > 0 && uniqueMatches.size() > static_cast<size_t>(maxMatches)) {
      uniqueMatches.resize(maxMatches);
    }
    matchList = std::move(uniqueMatches);
  }
}

}  // namespace

/**
 * @brief Compute effective thread counts using autoselect logic.
 *
 * When a config value is -1 (autoselect):
 * - preprocessingThreads: uses hardware_concurrency
 * - workerThreads (per GPU): min(4, hardware_concurrency / numGpus)
 */
void computeEffectiveThreadCounts(const SubstructSearchConfig& config,
                                  int                          numGpus,
                                  int&                         effectivePreprocessingThreads,
                                  int&                         effectiveWorkerThreads) {
  const int hwThreads        = static_cast<int>(std::thread::hardware_concurrency());
  const int effectiveNumGpus = std::max(1, numGpus);

  effectivePreprocessingThreads =
    (config.preprocessingThreads == -1) ? hwThreads : std::max(1, config.preprocessingThreads);

  effectiveWorkerThreads = (config.workerThreads == -1) ? std::min(4, std::max(1, hwThreads / effectiveNumGpus)) :
                                                          std::max(1, config.workerThreads);
}

namespace {

// Returns false when selectedTargetIndices was ignored and every target was searched.
bool getSubstructMatchesImpl(const std::vector<const RDKit::ROMol*>& targets,
                             const std::vector<const RDKit::ROMol*>& queries,
                             SubstructSearchResults&                 results,
                             SubstructAlgorithm                      algorithm,
                             cudaStream_t                            stream,
                             const SubstructSearchConfig&            config,
                             HasSubstructMatchResults*               boolResults,
                             std::vector<int>*                       countResults,
                             const PersistentDeviceTargets*          persistentTargets     = nullptr,
                             SubstructSearchWorkspace*               workspace             = nullptr,
                             const std::vector<int>*                 selectedTargetIndices = nullptr) {
  // CUDA sources build with --default-stream=per-thread but C++ sources use the legacy default stream, so a null
  // stream means a different stream on each side. Resolve it to an explicit handle before handing it to host-compiled
  // code such as MoleculesDevice, or the synchronization below would not cover the query upload.
  if (stream == nullptr) {
    stream = cudaStreamPerThread;
  }
  const int numTargets = static_cast<int>(targets.size());
  const int numQueries = static_cast<int>(queries.size());

  if (numTargets == 0 || numQueries == 0) {
    results.resize(numTargets, numQueries);
    return true;
  }

  std::vector<int> gpuIds = config.gpuIds;
  if (gpuIds.empty()) {
    int currentDevice = 0;
    cudaCheckError(cudaGetDevice(&currentDevice));
    gpuIds.push_back(currentDevice);
  }
  const int numGpus = static_cast<int>(gpuIds.size());

  int effectivePreprocessingThreads, effectiveWorkerThreads;
  computeEffectiveThreadCounts(config, numGpus, effectivePreprocessingThreads, effectiveWorkerThreads);

  ScopedNvtxRange overloadRange(
    "getSubstructMatches T=" + std::to_string(numTargets) + " Q=" + std::to_string(numQueries) +
    " batch=" + std::to_string(config.batchSize) + " prep=" + std::to_string(effectivePreprocessingThreads) +
    " workers=" + std::to_string(effectiveWorkerThreads) + " gpus=" + std::to_string(numGpus));

  SubstructSearchConfig effectiveConfig = config;
  effectiveConfig.preprocessingThreads  = effectivePreprocessingThreads;
  effectiveConfig.workerThreads         = effectiveWorkerThreads;
  effectiveConfig.gpuIds                = gpuIds;
  if (boolResults == nullptr && config.uniquify) {
    // Duplicates must be removed before the match cap is applied, so collect every mapping and truncate afterwards.
    effectiveConfig.maxMatches = 0;
  }

  {
    ScopedNvtxRange setupRange("Prepare search context");
    if (boolResults != nullptr || countResults != nullptr) {
      // Only flags or counts are collected; skip reserving sparse match storage.
      results.numTargets = numTargets;
      results.numQueries = numQueries;
      results.matches.clear();
    } else {
      results.resize(numTargets, numQueries);
    }
  }

  ScopedNvtxRange  buildRange2("Build host query data structures");
  std::vector<int> emptySortOrder;
  MoleculesHost    queriesHost = buildQueryBatchParallel(queries, emptySortOrder, effectivePreprocessingThreads);
  buildRange2.pop();

  ScopedNvtxRange  buildRange3("Build device query data structures");
  MoleculesDevice  localQueriesDevice;
  MoleculesDevice& queriesDevice = workspace != nullptr ? workspace->queriesDevice : localQueriesDevice;
  queriesDevice.setStream(stream);
  buildRange3.pop();

  ScopedNvtxRange buildRange4("Copy queries to device");
  queriesDevice.copyFromHost(queriesHost);
  buildRange4.pop();

  ScopedNvtxRange              leafRange("Build LeafSubpatterns");
  RecursivePatternPreprocessor recursivePreprocessor;
  recursivePreprocessor.buildPatterns(queriesHost);
  recursivePreprocessor.syncToDevice(stream);
  leafRange.pop();

  // Ensure queries and patterns are fully copied before workers start using them.
  // Workers use different streams, so we need an explicit sync here.
  cudaCheckError(cudaStreamSynchronize(stream));

  const LeafSubpatterns& leafSubpatterns = recursivePreprocessor.leafSubpatterns();
  QueryPreprocessContext queryContext;
  // Borrow the workspace's pinned buffer for the duration of this search.
  struct LentQueryAtomCounts {
    SubstructSearchWorkspace* workspace;
    PinnedHostVector<int>&    counts;
    ~LentQueryAtomCounts() {
      if (workspace != nullptr) {
        workspace->queryAtomCounts = std::move(counts);
      }
    }
  } lentQueryAtomCounts{workspace, queryContext.queryAtomCounts};
  if (workspace != nullptr) {
    queryContext.queryAtomCounts = std::move(workspace->queryAtomCounts);
  }
  queryContext.numQueries = numQueries;
  queryContext.queryAtomCounts.resize(numQueries);
  queryContext.queryPipelineDepths.resize(numQueries);
  queryContext.queryMaxDepths.resize(numQueries);
  queryContext.queryHasPatterns.resize(numQueries);
  queryContext.queryNeedsFallback.resize(numQueries, 0);

  const int precomputedSize      = static_cast<int>(leafSubpatterns.perQueryPatterns.size());
  const int perQueryMaxDepthSize = static_cast<int>(leafSubpatterns.perQueryMaxDepth.size());

  int maxQueryAtoms = 0;

#pragma omp parallel num_threads(effectivePreprocessingThreads) reduction(max : maxQueryAtoms)
  {
#pragma omp for nowait
    for (int q = 0; q < numQueries; ++q) {
      const int atomStart             = queriesHost.batchAtomStarts[q];
      const int atomEnd               = queriesHost.batchAtomStarts[q + 1];
      const int atomCount             = atomEnd - atomStart;
      queryContext.queryAtomCounts[q] = atomCount;

      const int maxDepth = (q < perQueryMaxDepthSize) ? leafSubpatterns.perQueryMaxDepth[q] : 0;

      if (maxDepth >= kMaxSmartsNestingDepth) {
        queryContext.queryNeedsFallback[q]  = 1;
        queryContext.queryPipelineDepths[q] = 0;
        queryContext.queryMaxDepths[q]      = 0;
        queryContext.queryHasPatterns[q]    = 0;
      } else {
        const int depth                     = getQueryPipelineDepth(queriesHost, q);
        queryContext.queryPipelineDepths[q] = depth;
        queryContext.queryMaxDepths[q]      = maxDepth;

        const bool hasPatterns =
          (q < precomputedSize) && (maxDepth > 0 || !leafSubpatterns.perQueryPatterns[q][0].empty());
        queryContext.queryHasPatterns[q] = hasPatterns ? 1 : 0;
      }

      maxQueryAtoms = std::max(maxQueryAtoms, atomCount);
    }
  }

  queryContext.maxQueryAtoms = maxQueryAtoms;

  // Search workspaces hold recursive scratch only while a recursive query
  // runs; query admission budgets it separately from the base workspace.
  struct RecursiveScratchRelease {
    SubstructSearchWorkspace* workspace = nullptr;
    ~RecursiveScratchRelease() {
      if (workspace != nullptr) {
        workspace->releaseRecursiveScratch();
      }
    }
  } recursiveScratchRelease;
  if (workspace != nullptr && std::any_of(queryContext.queryHasPatterns.begin(),
                                          queryContext.queryHasPatterns.end(),
                                          [](int8_t value) { return value != 0; })) {
    recursiveScratchRelease.workspace = workspace;
  }

  // Recursive-pattern painting currently operates on contiguous
  // target ranges. Preserve correctness by bypassing selected-index screening
  // for those queries until that path supports indirection.
  const std::vector<int>* screenedTargetIndices = selectedTargetIndices;
  if (screenedTargetIndices != nullptr && std::any_of(queryContext.queryHasPatterns.begin(),
                                                      queryContext.queryHasPatterns.end(),
                                                      [](int8_t value) { return value != 0; })) {
    screenedTargetIndices = nullptr;
  }

  // Mutex shared between GPU batch accumulation and fallback queue processing
  std::mutex resultsMutex;

  // Create fallback queue to collect overflow and oversized targets.
  RDKitFallbackQueue
    fallbackQueue(&targets, &queries, &results, &resultsMutex, effectiveConfig.maxMatches, boolResults, countResults);

  // Enqueue all (target, query) pairs for queries that exceed recursion depth limit.
  {
    std::vector<RDKitFallbackEntry> depthFallbackEntries;
    for (int q = 0; q < numQueries; ++q) {
      if (queryContext.queryNeedsFallback[q]) {
        if (screenedTargetIndices == nullptr) {
          for (int t = 0; t < numTargets; ++t) {
            depthFallbackEntries.push_back({t, q});
          }
        } else {
          for (const int t : *screenedTargetIndices) {
            depthFallbackEntries.push_back({t, q});
          }
        }
      }
    }
    if (!depthFallbackEntries.empty()) {
      fallbackQueue.enqueue(depthFallbackEntries);
    }
  }

  runPipelinedSubstructSearch(targets,
                              queriesHost,
                              queriesDevice,
                              recursivePreprocessor,
                              queryContext,
                              results,
                              algorithm,
                              stream,
                              effectiveConfig,
                              effectivePreprocessingThreads,
                              &fallbackQueue,
                              boolResults,
                              countResults,
                              persistentTargets,
                              workspace,
                              screenedTargetIndices);

  // Process any remaining fallback entries after GPU work completes.
  while (fallbackQueue.tryProcessOne()) {
  }

  if (!boolResults && config.uniquify) {
    uniquifyResults(results, config.maxMatches);
  }
  return screenedTargetIndices == selectedTargetIndices;
}

}  // anonymous namespace

void getSubstructMatches(const std::vector<const RDKit::ROMol*>& targets,
                         const std::vector<const RDKit::ROMol*>& queries,
                         SubstructSearchResults&                 results,
                         SubstructAlgorithm                      algorithm,
                         cudaStream_t                            stream,
                         const SubstructSearchConfig&            config) {
  getSubstructMatchesImpl(targets, queries, results, algorithm, stream, config, nullptr, nullptr);
}

void countSubstructMatches(const std::vector<const RDKit::ROMol*>& targets,
                           const std::vector<const RDKit::ROMol*>& queries,
                           std::vector<int>&                       counts,
                           SubstructAlgorithm                      algorithm,
                           cudaStream_t                            stream,
                           const SubstructSearchConfig&            config) {
  const int numTargets = static_cast<int>(targets.size());
  const int numQueries = static_cast<int>(queries.size());

  counts.assign(static_cast<size_t>(numTargets) * numQueries, 0);

  SubstructSearchResults matchResults;
  SubstructSearchConfig  countConfig = config;
  countConfig.maxMatches             = 0;

  if (countConfig.uniquify) {
    // Uniquification requires the atom mappings: the counts-only GPU path only
    // retains the number of embeddings and cannot identify equivalent matches.
    getSubstructMatchesImpl(targets, queries, matchResults, algorithm, stream, countConfig, nullptr, nullptr);

    for (int targetIdx = 0; targetIdx < numTargets; ++targetIdx) {
      for (int queryIdx = 0; queryIdx < numQueries; ++queryIdx) {
        const size_t pairIdx = static_cast<size_t>(targetIdx) * numQueries + queryIdx;
        counts[pairIdx]      = matchResults.matchCount(targetIdx, queryIdx);
      }
    }
  } else {
    getSubstructMatchesImpl(targets, queries, matchResults, algorithm, stream, countConfig, nullptr, &counts);
  }
}

void hasSubstructMatch(const std::vector<const RDKit::ROMol*>& targets,
                       const std::vector<const RDKit::ROMol*>& queries,
                       HasSubstructMatchResults&               results,
                       SubstructAlgorithm                      algorithm,
                       cudaStream_t                            stream,
                       const SubstructSearchConfig&            config) {
  const int numTargets = static_cast<int>(targets.size());
  const int numQueries = static_cast<int>(queries.size());

  ScopedNvtxRange overloadRange("hasSubstructMatch T=" + std::to_string(numTargets) +
                                " Q=" + std::to_string(numQueries));

  results.resize(numTargets, numQueries);

  if (numTargets == 0 || numQueries == 0) {
    return;
  }

  SubstructSearchConfig  hasMatchConfig;
  SubstructSearchResults matchResults;
  {
    ScopedNvtxRange setupRange("hasSubstructMatch setup");
    hasMatchConfig            = config;
    hasMatchConfig.maxMatches = 1;
  }
  getSubstructMatchesImpl(targets, queries, matchResults, algorithm, stream, hasMatchConfig, &results, nullptr);

  for (auto& [pairIdx, matches] : matchResults.matches) {
    if (!matches.empty()) {
      results.hasMatch[static_cast<size_t>(pairIdx)] = 1;
    }
  }
}

std::shared_ptr<const PersistentDeviceTargets> makePersistentDeviceTargets(
  const std::vector<const RDKit::ROMol*>& targets,
  const MoleculesHost&                    targetsHost,
  const MoleculesDevice&                  targetsDevice) {
  if (targetsHost.numMolecules() != targets.size()) {
    throw std::invalid_argument("Persistent device targets do not match their molecules");
  }
  // Searches of these targets skip the per-call RDKit fallback screen, so every target must fit the GPU path.
  for (const RDKit::ROMol* target : targets) {
    if (target == nullptr || target->getNumAtoms() > kMaxTargetAtoms || requiresRDKitFallback(target)) {
      throw std::invalid_argument("Persistent targets must not need the RDKit fallback");
    }
  }
  auto batch      = std::make_shared<PersistentDeviceTargets>();
  batch->targets  = targets;
  batch->host     = &targetsHost;
  batch->device   = &targetsDevice;
  batch->metadata = measurePersistentTargets(targetsHost, static_cast<int>(targets.size()));
  cudaCheckError(cudaGetDevice(&batch->deviceId));
  return batch;
}

void hasSubstructMatch(const PersistentDeviceTargets& batch,
                       const RDKit::ROMol&            query,
                       std::vector<uint8_t>&          results,
                       SubstructAlgorithm             algorithm,
                       cudaStream_t                   stream,
                       const SubstructSearchConfig&   config,
                       SubstructSearchWorkspace*      workspace,
                       const std::vector<int>*        candidateTargetIndices) {
  if (workspace != nullptr && workspace->deviceId != batch.deviceId) {
    throw std::invalid_argument("A search workspace must be on the GPU holding the targets");
  }
  if (!config.gpuIds.empty() && config.gpuIds != std::vector<int>{batch.deviceId}) {
    throw std::invalid_argument(
      "Searches of persistent device targets run on the GPU holding them; gpuIds must be empty or name that GPU");
  }
  const WithDevice             device(batch.deviceId);
  std::unique_lock<std::mutex> workspaceLock;
  if (workspace != nullptr) {
    workspaceLock = std::unique_lock<std::mutex>(workspace->inUse);
  }

  std::vector<const RDKit::ROMol*> queries{&query};
  HasSubstructMatchResults         flagResults;
  SubstructSearchResults           unusedResults;
  SubstructSearchConfig            hasMatchConfig = config;
  hasMatchConfig.maxMatches                       = 1;
  hasMatchConfig.gpuIds                           = {batch.deviceId};
  flagResults.resize(static_cast<int>(batch.targets.size()), 1);
  bool selectionHonored = true;
  try {
    selectionHonored = getSubstructMatchesImpl(batch.targets,
                                               queries,
                                               unusedResults,
                                               algorithm,
                                               stream,
                                               hasMatchConfig,
                                               &flagResults,
                                               nullptr,
                                               &batch,
                                               workspace,
                                               candidateTargetIndices);
  } catch (...) {
    // A failed search can leave executor work in flight; drain it before the workspace is reused.
    cudaCheckErrorNoThrow(cudaDeviceSynchronize());
    throw;
  }
  if (candidateTargetIndices != nullptr && !selectionHonored) {
    // The search covered every target; report only the selected ones.
    std::vector<uint8_t> selected(candidateTargetIndices->size());
    for (std::size_t index = 0; index < selected.size(); ++index) {
      selected[index] = flagResults.hasMatch[static_cast<std::size_t>((*candidateTargetIndices)[index])];
    }
    std::fill(flagResults.hasMatch.begin(), flagResults.hasMatch.end(), 0);
    for (std::size_t index = 0; index < selected.size(); ++index) {
      flagResults.hasMatch[static_cast<std::size_t>((*candidateTargetIndices)[index])] = selected[index];
    }
  }
  results = std::move(flagResults.hasMatch);
}

std::shared_ptr<SubstructSearchWorkspace> makeSubstructSearchWorkspace(int deviceId) {
  const WithDevice device(deviceId);
  return std::make_shared<SubstructSearchWorkspace>(deviceId);
}

namespace {

/// GPU executors a search workspace with this configuration keeps on its device.
int searchWorkspaceExecutorCount(const SubstructSearchConfig& config) {
  const int workers = config.workerThreads == -1 ? 4 : std::max(1, config.workerThreads);
  return workers * resolveExecutorsPerRunner(config.executorsPerRunner, workers);
}

}  // namespace

std::size_t estimateSubstructSearchWorkspaceBytes(const SubstructSearchConfig& config) {
  const std::size_t batchSize       = static_cast<std::size_t>(std::max(1, config.batchSize));
  const std::size_t executors       = static_cast<std::size_t>(searchWorkspaceExecutorCount(config));
  const std::size_t overflowBuffers = config.algorithm == SubstructAlgorithm::GSI ? 2U : 1U;
  const std::size_t overflowPerExecutor =
    batchSize * overflowBuffers * static_cast<std::size_t>(kOverflowEntriesPerBuffer) * sizeof(PartialMatch) * 3U / 2U;
  const std::size_t auxiliaryPerExecutor = batchSize * 2048U + 8U * 1024U * 1024U;
  return executors * (overflowPerExecutor + auxiliaryPerExecutor);
}

std::size_t estimateRecursiveScratchBytes(const SubstructSearchConfig& config) {
  // Recursive-pattern painting grows per-executor scratch for up to
  // max(batchSize, 1024) blocks, each with two overflow buffers and a label
  // matrix, by 1.5x (see RecursivePatternPreprocessor).
  const std::size_t batchSize   = static_cast<std::size_t>(std::max(1, config.batchSize));
  const std::size_t paintBlocks = std::max<std::size_t>(batchSize, 1024U);
  const std::size_t perExecutor = paintBlocks *
                                  (2U * static_cast<std::size_t>(kOverflowEntriesPerBuffer) * sizeof(PartialMatch) +
                                   kLabelMatrixWords * sizeof(std::uint32_t)) *
                                  3U / 2U;
  return static_cast<std::size_t>(searchWorkspaceExecutorCount(config)) * perExecutor;
}

}  // namespace nvMolKit
