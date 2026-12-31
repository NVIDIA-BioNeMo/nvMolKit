// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <GraphMol/Atom.h>
#include <GraphMol/Bond.h>
#include <GraphMol/ROMol.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <exception>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/aap.h"
#include "src/aap_threads.h"
#include "src/diversity_picker_algorithms.cuh"
#include "src/utils/cccl_compat.h"
#include "src/utils/cuda_error_check.h"
#include "src/utils/device_vector.h"
#include "src/utils/host_vector.h"

namespace cg = cooperative_groups;

namespace nvMolKit {
namespace {

// TODO: Support molecules with more than 64 atoms.
constexpr int           kMaxAtoms        = 64;
constexpr int           kSharedStride    = kMaxAtoms + 1;
constexpr int           kThreads         = 256;
constexpr int           kWarpSize        = 32;
constexpr int           kWarps           = kThreads / kWarpSize;
constexpr std::uint64_t kFnvOffset       = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime        = 1099511628211ULL;
constexpr std::uint64_t kSignedInt64Mask = (1ULL << 63) - 1;

struct AapHostDescriptors {
  std::vector<std::int64_t> moleculeAtomOffsets{0};
  std::vector<std::int64_t> atomBinOffsets{0};
  std::vector<std::int64_t> atomPathLengths;
  std::vector<std::int16_t> atomNumbers;
  std::vector<std::uint8_t> aromatic;
  std::vector<std::int16_t> binIds;
  std::vector<std::int32_t> binCounts;
};

struct AapDeviceDescriptors {
  explicit AapDeviceDescriptors(const AapHostDescriptors& host, cudaStream_t stream)
      : moleculeAtomOffsets(host.moleculeAtomOffsets.size(), stream),
        atomBinOffsets(host.atomBinOffsets.size(), stream),
        atomPathLengths(host.atomPathLengths.size(), stream),
        atomNumbers(host.atomNumbers.size(), stream),
        aromatic(host.aromatic.size(), stream),
        binIds(host.binIds.size(), stream),
        binCounts(host.binCounts.size(), stream) {
    moleculeAtomOffsets.copyFromHost(host.moleculeAtomOffsets);
    atomBinOffsets.copyFromHost(host.atomBinOffsets);
    atomPathLengths.copyFromHost(host.atomPathLengths);
    atomNumbers.copyFromHost(host.atomNumbers);
    aromatic.copyFromHost(host.aromatic);
    binIds.copyFromHost(host.binIds);
    binCounts.copyFromHost(host.binCounts);
  }

  AsyncDeviceVector<std::int64_t> moleculeAtomOffsets;
  AsyncDeviceVector<std::int64_t> atomBinOffsets;
  AsyncDeviceVector<std::int64_t> atomPathLengths;
  AsyncDeviceVector<std::int16_t> atomNumbers;
  AsyncDeviceVector<std::uint8_t> aromatic;
  AsyncDeviceVector<std::int16_t> binIds;
  AsyncDeviceVector<std::int32_t> binCounts;
};

int aapBondCode(const RDKit::Bond& bond) {
  switch (bond.getBondType()) {
    case RDKit::Bond::SINGLE:
      return 1;
    case RDKit::Bond::DOUBLE:
      return 2;
    case RDKit::Bond::TRIPLE:
      return 3;
    case RDKit::Bond::AROMATIC:
      return 4;
    default:
      throw std::invalid_argument("AAP supports only single, double, triple, and aromatic bonds");
  }
}

void collectRootedPathBins(const RDKit::ROMol&                   mol,
                           const unsigned int                    currentAtom,
                           const int                             depth,
                           const int                             maxDepth,
                           const int                             histogramBins,
                           const std::uint64_t                   pathCode,
                           std::vector<std::uint8_t>&            visited,
                           std::map<std::int16_t, std::int32_t>& counts,
                           std::int64_t&                         pathCount) {
  if (depth == maxDepth) {
    return;
  }

  const auto* atom       = mol.getAtomWithIdx(currentAtom);
  auto [bondIt, bondEnd] = mol.getAtomBonds(atom);
  while (bondIt != bondEnd) {
    const auto* bond      = mol[*bondIt];
    const auto  otherAtom = bond->getOtherAtomIdx(currentAtom);
    ++bondIt;
    if (visited[otherAtom]) {
      continue;
    }

    const auto* neighbor = mol.getAtomWithIdx(otherAtom);
    const auto  atomCode = neighbor->getAtomicNum() + (neighbor->getIsAromatic() ? 108 : 0);
    const auto  token    = static_cast<std::uint64_t>(aapBondCode(*bond) * 256 + atomCode);
    const auto  nextCode = ((pathCode ^ token) * kFnvPrime) & kSignedInt64Mask;
    const auto  bin      = static_cast<std::int16_t>(nextCode % static_cast<std::uint64_t>(histogramBins));
    ++counts[bin];
    ++pathCount;

    visited[otherAtom] = 1;
    collectRootedPathBins(mol, otherAtom, depth + 1, maxDepth, histogramBins, nextCode, visited, counts, pathCount);
    visited[otherAtom] = 0;
  }
}

void validateOptions(const AapOptions& options) {
  detail::validateAapThreadCount(options.numThreads);
  if (options.maxPathLength <= 0) {
    throw std::invalid_argument("maxPathLength must be positive");
  }
  if (options.histogramBins <= 0 || options.histogramBins > std::numeric_limits<std::int16_t>::max()) {
    throw std::invalid_argument("histogramBins must be between 1 and 32767");
  }
  if (options.sinkhornIterations <= 0) {
    throw std::invalid_argument("sinkhornIterations must be positive");
  }
  if (!(options.sinkhornTemperature > 0.0F) || !std::isfinite(options.sinkhornTemperature)) {
    throw std::invalid_argument("sinkhornTemperature must be finite and positive");
  }
  if (options.sinkhornTemperature < std::numeric_limits<float>::min()) {
    throw std::invalid_argument("sinkhornTemperature must be at least the smallest positive normal float");
  }
}

bool hasUnsupportedBond(const RDKit::ROMol& mol) {
  for (const auto* bond : mol.bonds()) {
    const auto type = bond->getBondType();
    if (type != RDKit::Bond::SINGLE && type != RDKit::Bond::DOUBLE && type != RDKit::Bond::TRIPLE &&
        type != RDKit::Bond::AROMATIC) {
      return true;
    }
  }
  return false;
}

void appendIndices(std::ostringstream& message, const char* reason, const std::vector<int>& indices) {
  constexpr std::size_t kShown = 10;
  if (indices.empty()) {
    return;
  }
  message << (message.tellp() > 0 ? "; " : "") << reason << " at indices [";
  for (std::size_t position = 0; position < std::min(indices.size(), kShown); ++position) {
    message << (position > 0 ? ", " : "") << indices[position];
  }
  if (indices.size() > kShown) {
    message << ", ... (" << indices.size() << " total)";
  }
  message << "]";
}

void validateMolecules(const std::vector<const RDKit::ROMol*>& molecules) {
  std::vector<int> none;
  std::vector<int> empty;
  std::vector<int> tooManyAtoms;
  std::vector<int> unsupportedBonds;
  for (std::size_t index = 0; index < molecules.size(); ++index) {
    const auto* mol      = molecules[index];
    const int   position = static_cast<int>(index);
    if (mol == nullptr) {
      none.push_back(position);
    } else if (mol->getNumAtoms() == 0) {
      empty.push_back(position);
    } else if (mol->getNumAtoms() > kMaxAtoms) {
      tooManyAtoms.push_back(position);
    } else if (hasUnsupportedBond(*mol)) {
      unsupportedBonds.push_back(position);
    }
  }
  if (none.empty() && empty.empty() && tooManyAtoms.empty() && unsupportedBonds.empty()) {
    return;
  }
  std::ostringstream message;
  appendIndices(message, "None molecules", none);
  appendIndices(message, "empty molecules", empty);
  appendIndices(message, ("molecules with more than " + std::to_string(kMaxAtoms) + " atoms").c_str(), tooManyAtoms);
  appendIndices(message, "bonds other than single, double, triple, or aromatic", unsupportedBonds);
  throw AapInvalidMoleculesError("AAP cannot process " + message.str(),
                                 std::move(none),
                                 std::move(empty),
                                 std::move(tooManyAtoms),
                                 std::move(unsupportedBonds));
}

struct MoleculeDescriptor {
  std::vector<std::int16_t> atomNumbers;
  std::vector<std::uint8_t> aromatic;
  std::vector<std::int64_t> atomPathLengths;
  std::vector<std::int64_t> atomBinCounts;
  std::vector<std::int16_t> binIds;
  std::vector<std::int32_t> binCounts;
};

MoleculeDescriptor describeMolecule(const RDKit::ROMol& mol, const AapOptions& options) {
  MoleculeDescriptor        result;
  const auto                numAtoms = mol.getNumAtoms();
  std::vector<std::uint8_t> visited(numAtoms, 0);
  for (unsigned int atomIdx = 0; atomIdx < numAtoms; ++atomIdx) {
    const auto* atom = mol.getAtomWithIdx(atomIdx);
    result.atomNumbers.push_back(static_cast<std::int16_t>(atom->getAtomicNum()));
    result.aromatic.push_back(static_cast<std::uint8_t>(atom->getIsAromatic()));

    std::map<std::int16_t, std::int32_t> counts;
    std::int64_t                         pathCount = 0;
    visited[atomIdx]                               = 1;
    collectRootedPathBins(mol,
                          atomIdx,
                          0,
                          options.maxPathLength,
                          options.histogramBins,
                          kFnvOffset,
                          visited,
                          counts,
                          pathCount);
    visited[atomIdx] = 0;

    result.atomPathLengths.push_back(pathCount);
    result.atomBinCounts.push_back(static_cast<std::int64_t>(counts.size()));
    for (const auto& [bin, count] : counts) {
      result.binIds.push_back(bin);
      result.binCounts.push_back(count);
    }
  }
  return result;
}

AapHostDescriptors buildDescriptors(const std::vector<const RDKit::ROMol*>& molecules, const AapOptions& options) {
  validateMolecules(molecules);

  // Rooted-path enumeration dominates host time and is independent per molecule.
  const std::size_t               numMolecules = molecules.size();
  std::vector<MoleculeDescriptor> perMolecule(numMolecules);
  const std::size_t               numThreads =
    detail::aapDescriptorThreadCount(numMolecules, options.numThreads, std::thread::hardware_concurrency());
  std::vector<std::exception_ptr> failures(numThreads);
  const auto                      describeShare = [&](const std::size_t worker) {
    try {
      for (std::size_t index = worker; index < numMolecules; index += numThreads) {
        perMolecule[index] = describeMolecule(*molecules[index], options);
      }
    } catch (...) {
      failures[worker] = std::current_exception();
    }
  };
  // The calling thread takes the first share, so small inputs start no threads.
  std::vector<std::thread> workers;
  workers.reserve(numThreads - 1);
  try {
    for (std::size_t worker = 1; worker < numThreads; ++worker) {
      workers.emplace_back(describeShare, worker);
    }
  } catch (...) {
    // A joinable thread must not be destroyed, so join the workers that started before rethrowing.
    for (auto& thread : workers) {
      thread.join();
    }
    throw;
  }
  describeShare(0);
  for (auto& thread : workers) {
    thread.join();
  }
  for (const auto& failure : failures) {
    if (failure) {
      std::rethrow_exception(failure);
    }
  }

  AapHostDescriptors result;
  for (const auto& molecule : perMolecule) {
    for (std::size_t atom = 0; atom < molecule.atomNumbers.size(); ++atom) {
      result.atomBinOffsets.push_back(result.atomBinOffsets.back() + molecule.atomBinCounts[atom]);
    }
    result.atomNumbers.insert(result.atomNumbers.end(), molecule.atomNumbers.begin(), molecule.atomNumbers.end());
    result.aromatic.insert(result.aromatic.end(), molecule.aromatic.begin(), molecule.aromatic.end());
    result.atomPathLengths.insert(result.atomPathLengths.end(),
                                  molecule.atomPathLengths.begin(),
                                  molecule.atomPathLengths.end());
    result.binIds.insert(result.binIds.end(), molecule.binIds.begin(), molecule.binIds.end());
    result.binCounts.insert(result.binCounts.end(), molecule.binCounts.begin(), molecule.binCounts.end());
    result.moleculeAtomOffsets.push_back(static_cast<std::int64_t>(result.atomNumbers.size()));
  }
  return result;
}

bool sameAtomDescriptor(const AapHostDescriptors& descriptors, const std::int64_t left, const std::int64_t right) {
  if (descriptors.atomNumbers[left] != descriptors.atomNumbers[right] ||
      descriptors.aromatic[left] != descriptors.aromatic[right] ||
      descriptors.atomPathLengths[left] != descriptors.atomPathLengths[right]) {
    return false;
  }
  const auto leftBinStart  = descriptors.atomBinOffsets[left];
  const auto leftBinEnd    = descriptors.atomBinOffsets[left + 1];
  const auto rightBinStart = descriptors.atomBinOffsets[right];
  const auto rightBinEnd   = descriptors.atomBinOffsets[right + 1];
  if (leftBinEnd - leftBinStart != rightBinEnd - rightBinStart) {
    return false;
  }
  for (std::int64_t binOffset = 0; binOffset < leftBinEnd - leftBinStart; ++binOffset) {
    if (descriptors.binIds[leftBinStart + binOffset] != descriptors.binIds[rightBinStart + binOffset] ||
        descriptors.binCounts[leftBinStart + binOffset] != descriptors.binCounts[rightBinStart + binOffset]) {
      return false;
    }
  }
  return true;
}

bool sameMoleculeDescriptor(const AapHostDescriptors& descriptors, const int left, const int right) {
  const auto leftAtomStart  = descriptors.moleculeAtomOffsets[left];
  const auto leftAtomEnd    = descriptors.moleculeAtomOffsets[left + 1];
  const auto rightAtomStart = descriptors.moleculeAtomOffsets[right];
  const auto rightAtomEnd   = descriptors.moleculeAtomOffsets[right + 1];
  if (leftAtomEnd - leftAtomStart != rightAtomEnd - rightAtomStart) {
    return false;
  }

  std::vector<std::uint8_t> matched(rightAtomEnd - rightAtomStart, 0);
  for (std::int64_t atomOffset = 0; atomOffset < leftAtomEnd - leftAtomStart; ++atomOffset) {
    bool found = false;
    for (std::int64_t rightOffset = 0; rightOffset < rightAtomEnd - rightAtomStart; ++rightOffset) {
      if (!matched[rightOffset] &&
          sameAtomDescriptor(descriptors, leftAtomStart + atomOffset, rightAtomStart + rightOffset)) {
        matched[rightOffset] = 1;
        found                = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

//! Identical descriptor multisets score exactly 1 regardless of Sinkhorn convergence. Groups are keyed by their first
//! member so every pair lookup on the device is a single comparison.
std::vector<int> descriptorGroups(const AapHostDescriptors& descriptors) {
  const auto mix = [](std::uint64_t hash, const std::uint64_t value) { return (hash ^ value) * kFnvPrime; };

  const int        numMolecules = static_cast<int>(descriptors.moleculeAtomOffsets.size()) - 1;
  std::vector<int> groups(numMolecules);
  std::unordered_map<std::uint64_t, std::vector<int>> representatives;
  std::vector<std::uint64_t>                          atomHashes;
  for (int molecule = 0; molecule < numMolecules; ++molecule) {
    atomHashes.clear();
    for (auto atom = descriptors.moleculeAtomOffsets[molecule]; atom < descriptors.moleculeAtomOffsets[molecule + 1];
         ++atom) {
      std::uint64_t hash = kFnvOffset;
      hash               = mix(hash, static_cast<std::uint64_t>(descriptors.atomNumbers[atom]));
      hash               = mix(hash, descriptors.aromatic[atom]);
      hash               = mix(hash, static_cast<std::uint64_t>(descriptors.atomPathLengths[atom]));
      for (auto bin = descriptors.atomBinOffsets[atom]; bin < descriptors.atomBinOffsets[atom + 1]; ++bin) {
        hash = mix(hash, static_cast<std::uint64_t>(descriptors.binIds[bin]));
        hash = mix(hash, static_cast<std::uint64_t>(descriptors.binCounts[bin]));
      }
      atomHashes.push_back(hash);
    }
    std::sort(atomHashes.begin(), atomHashes.end());
    std::uint64_t moleculeHash = kFnvOffset;
    for (const auto atomHash : atomHashes) {
      moleculeHash = mix(moleculeHash, atomHash);
    }

    auto& candidates = representatives[moleculeHash];
    groups[molecule] = molecule;
    const auto match = std::find_if(candidates.begin(), candidates.end(), [&](const int representative) {
      return sameMoleculeDescriptor(descriptors, representative, molecule);
    });
    if (match != candidates.end()) {
      groups[molecule] = *match;
    } else {
      candidates.push_back(molecule);
    }
  }
  return groups;
}

struct AapDeviceView {
  const std::int64_t* moleculeAtomOffsets;
  const std::int64_t* atomBinOffsets;
  const std::int64_t* atomPathLengths;
  const std::int16_t* atomNumbers;
  const std::uint8_t* aromatic;
  const std::int16_t* binIds;
  const std::int32_t* binCounts;
  const int*          groups;
};

// Picker loops call accumulateDistances inside a conditional graph body, where a memset node faults on sm_100.
__global__ void resetCountKernel(int* count) {
  *count = 0;
}

template <typename Op>
__global__ void compactCandidatesKernel(const int numItems, const Op op, int* candidates, int* count) {
  const int candidate = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (candidate >= numItems || op.skip(candidate)) {
    return;
  }
  candidates[atomicAdd(count, 1)] = candidate;
}

using Warp = cg::thread_block_tile<kWarpSize>;

__device__ __forceinline__ Warp thisWarp() {
  return cg::tiled_partition<kWarpSize>(cg::this_thread_block());
}

__device__ __forceinline__ float warpMax(const Warp& warp, const float value) {
  // cuda::std::fmax rather than cg::greater so a NaN lane does not win the reduction.
  return cg::reduce(warp, value, [](const float a, const float b) { return cuda::std::fmax(a, b); });
}

__device__ __forceinline__ float warpSum(const Warp& warp, const float value) {
  return cg::reduce(warp, value, cg::plus<float>());
}

//! Stores in @p normalizers the log-sum-exp of each row (or column) of transport - rowNormalizers - columnNormalizers,
//! given the other axis's @p otherNormalizers. One warp per line.
template <bool Rows>
__device__ void normalizeLines(const float* transport,
                               const int    squareSize,
                               const float* otherNormalizers,
                               float*       normalizers) {
  const Warp warp = thisWarp();
  const int  lane = static_cast<int>(warp.thread_rank());
  for (int line = static_cast<int>(warp.meta_group_rank()); line < squareSize; line += kWarps) {
    const auto at = [&](const int offset) {
      if constexpr (Rows) {
        return transport[line * kSharedStride + offset] - otherNormalizers[offset];
      } else {
        return transport[offset * kSharedStride + line] - otherNormalizers[offset];
      }
    };
    float maximum = -cuda::std::numeric_limits<float>::infinity();
    for (int offset = lane; offset < squareSize; offset += kWarpSize) {
      maximum = cuda::std::fmax(maximum, at(offset));
    }
    maximum   = warpMax(warp, maximum);
    float sum = 0.0F;
    for (int offset = lane; offset < squareSize; offset += kWarpSize) {
      sum += cuda::std::exp(at(offset) - maximum);
    }
    const float normalizer = maximum + cuda::std::log(warpSum(warp, sum));
    if (lane == 0) {
      normalizers[line] = normalizer;
    }
  }
}

//! Rewrites each row of @p transport from scores to (score - rowMaximum) / temperature and stores the maxima in
//! @p rowMaxima, one warp per row. Shifting keeps the values and normalizers small, so small temperatures do not round
//! away the normalization terms.
__device__ void shiftRows(float* transport, const int squareSize, const float temperature, float* rowMaxima) {
  const Warp warp = thisWarp();
  const int  lane = static_cast<int>(warp.thread_rank());
  for (int line = static_cast<int>(warp.meta_group_rank()); line < squareSize; line += kWarps) {
    float* const row     = transport + line * kSharedStride;
    float        maximum = -cuda::std::numeric_limits<float>::infinity();
    for (int offset = lane; offset < squareSize; offset += kWarpSize) {
      maximum = cuda::std::fmax(maximum, row[offset]);
    }
    maximum = warpMax(warp, maximum);
    for (int offset = lane; offset < squareSize; offset += kWarpSize) {
      row[offset] = (row[offset] - maximum) / temperature;
    }
    if (lane == 0) {
      rowMaxima[line] = maximum;
    }
  }
}

//! Block-wide AAP similarity of one ordered pair. Every thread must call this; the result is valid in all threads.
//! @p transport is written once and never modified afterwards; the normalized log transport plan is
//! transport[row][column] - rowNormalizers[row] - columnNormalizers[column].
//! Uses __syncthreads(): cg::thread_block::sync() emits a non-aligned barrier that costs registers here.
__device__ float aapPairSimilarity(const AapDeviceView& view,
                                   const int            source,
                                   const int            candidate,
                                   const float          temperature,
                                   const int            iterations,
                                   float*               transport,
                                   float*               normalizers,
                                   float*               partials) {
  const int thread         = static_cast<int>(cg::this_thread_block().thread_rank());
  const int leftStart      = static_cast<int>(view.moleculeAtomOffsets[source]);
  const int rightStart     = static_cast<int>(view.moleculeAtomOffsets[candidate]);
  const int leftCount      = static_cast<int>(view.moleculeAtomOffsets[source + 1]) - leftStart;
  const int candidateAtoms = static_cast<int>(view.moleculeAtomOffsets[candidate + 1]) - rightStart;
  const int squareSize     = max(leftCount, candidateAtoms);

  float* rowNormalizers    = normalizers;
  float* columnNormalizers = normalizers + kMaxAtoms;
  float* rowMaxima         = normalizers + 2 * kMaxAtoms;

  for (int linear = thread; linear < squareSize * squareSize; linear += kThreads) {
    const int row    = linear / squareSize;
    const int column = linear % squareSize;
    float     score  = 0.0F;
    if (row < leftCount && column < candidateAtoms &&
        view.atomNumbers[leftStart + row] == view.atomNumbers[rightStart + column] &&
        view.aromatic[leftStart + row] == view.aromatic[rightStart + column]) {
      std::int64_t leftPosition  = view.atomBinOffsets[leftStart + row];
      const auto   leftEnd       = view.atomBinOffsets[leftStart + row + 1];
      std::int64_t rightPosition = view.atomBinOffsets[rightStart + column];
      const auto   rightEnd      = view.atomBinOffsets[rightStart + column + 1];
      std::int64_t overlap       = 0;
      while (leftPosition < leftEnd && rightPosition < rightEnd) {
        const auto leftBin  = view.binIds[leftPosition];
        const auto rightBin = view.binIds[rightPosition];
        if (leftBin == rightBin) {
          overlap += min(view.binCounts[leftPosition], view.binCounts[rightPosition]);
          ++leftPosition;
          ++rightPosition;
        } else if (leftBin < rightBin) {
          ++leftPosition;
        } else {
          ++rightPosition;
        }
      }
      const auto largestPathCount =
        max(view.atomPathLengths[leftStart + row], view.atomPathLengths[rightStart + column]);
      score = static_cast<float>(overlap + 1) / static_cast<float>(2 * largestPathCount - overlap + 1);
    }
    transport[row * kSharedStride + column] = score;
  }
  for (int line = thread; line < squareSize; line += kThreads) {
    columnNormalizers[line] = 0.0F;
  }
  __syncthreads();
  shiftRows(transport, squareSize, temperature, rowMaxima);
  __syncthreads();

  for (int iteration = 0; iteration < iterations; ++iteration) {
    normalizeLines<true>(transport, squareSize, columnNormalizers, rowNormalizers);
    __syncthreads();
    normalizeLines<false>(transport, squareSize, rowNormalizers, columnNormalizers);
    __syncthreads();
  }

  float matched = 0.0F;
  for (int linear = thread; linear < leftCount * candidateAtoms; linear += kThreads) {
    const int   row      = linear / candidateAtoms;
    const int   column   = linear % candidateAtoms;
    const float logValue = transport[row * kSharedStride + column];
    matched += cuda::std::exp(logValue - rowNormalizers[row] - columnNormalizers[column]) *
               (logValue * temperature + rowMaxima[row]);
  }
  const Warp  warp      = thisWarp();
  const float warpTotal = warpSum(warp, matched);
  if (warp.thread_rank() == 0) {
    partials[warp.meta_group_rank()] = warpTotal;
  }
  __syncthreads();
  float total = 0.0F;
  for (int index = 0; index < kWarps; ++index) {
    total += partials[index];
  }
  // The next pair overwrites the shared buffers read above.
  __syncthreads();
  return total / (2.0F * static_cast<float>(leftCount) - total + 1e-10F);
}

template <typename Op>
__global__ void aapDistanceKernel(const AapDeviceView view,
                                  const int*          candidates,
                                  const int*          candidateCount,
                                  const int*          sources,
                                  const int           numSources,
                                  const int           numItems,
                                  const float         temperature,
                                  const int           iterations,
                                  const Op            op) {
  __shared__ float transport[kMaxAtoms * kSharedStride];
  __shared__ float normalizers[3 * kMaxAtoms];
  __shared__ float partials[kWarps];

  const bool isThread0 = cg::this_thread_block().thread_rank() == 0;
  const int  count     = *candidateCount;
  for (int position = static_cast<int>(blockIdx.x); position < count; position += static_cast<int>(gridDim.x)) {
    const int candidate = candidates[position];
    auto      state     = op.start(candidate);
    for (int ordinal = 0; ordinal < numSources; ++ordinal) {
      const int source = sources[ordinal];
      if (source < 0 || source >= numItems) {
        continue;
      }
      // Identical descriptors score exactly 1 regardless of Sinkhorn convergence.
      const float distance =
        view.groups[candidate] == view.groups[source] ?
          0.0F :
          1.0F - aapPairSimilarity(view, source, candidate, temperature, iterations, transport, normalizers, partials);
      if (isThread0) {
        op.visit(state, ordinal, source == candidate, distance);
      }
    }
    if (isThread0) {
      op.finish(candidate, state);
    }
  }
}

class AapDistanceProvider {
 public:
  AapDistanceProvider(const std::vector<const RDKit::ROMol*>& molecules, const AapOptions& options, cudaStream_t stream)
      : options_(options),
        numItems_(static_cast<int>(molecules.size())),
        hostDescriptors_(buildDescriptors(molecules, options)),
        descriptors_(hostDescriptors_, stream),
        groups_(numItems_, stream),
        candidates_(numItems_, stream),
        candidateCount_(0, stream) {
    groups_.copyFromHost(descriptorGroups(hostDescriptors_));
    int device = 0;
    int numSms = 0;
    cudaCheckError(cudaGetDevice(&device));
    cudaCheckError(cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, device));
    gridSize_ = std::max(1, std::min(numItems_, numSms * kBlocksPerSm));
  }

  int size() const { return numItems_; }
  //! Sinkhorn pairs are expensive, so Leader resolves one candidate at a time rather than scoring rejected ones.
  int leaderWindow() const { return 1; }

  template <typename Op>
  void accumulateDistances(const int* sources, const int numSources, const Op& op, cudaStream_t stream) {
    if (numItems_ == 0 || numSources == 0) {
      return;
    }
    resetCountKernel<<<1, 1, 0, stream>>>(candidateCount_.data());
    cudaCheckError(cudaGetLastError());
    compactCandidatesKernel<<<compat::ceil_div(numItems_, kThreads), kThreads, 0, stream>>>(numItems_,
                                                                                            op,
                                                                                            candidates_.data(),
                                                                                            candidateCount_.data());
    cudaCheckError(cudaGetLastError());
    const AapDeviceView view{descriptors_.moleculeAtomOffsets.data(),
                             descriptors_.atomBinOffsets.data(),
                             descriptors_.atomPathLengths.data(),
                             descriptors_.atomNumbers.data(),
                             descriptors_.aromatic.data(),
                             descriptors_.binIds.data(),
                             descriptors_.binCounts.data(),
                             groups_.data()};
    aapDistanceKernel<<<gridSize_, kThreads, 0, stream>>>(view,
                                                          candidates_.data(),
                                                          candidateCount_.data(),
                                                          sources,
                                                          numSources,
                                                          numItems_,
                                                          options_.sinkhornTemperature,
                                                          options_.sinkhornIterations,
                                                          op);
    cudaCheckError(cudaGetLastError());
  }

 private:
  static constexpr int kBlocksPerSm = 4;

  AapOptions             options_;
  int                    numItems_;
  AapHostDescriptors     hostDescriptors_;
  AapDeviceDescriptors   descriptors_;
  AsyncDeviceVector<int> groups_;
  AsyncDeviceVector<int> candidates_;
  AsyncDevicePtr<int>    candidateCount_;
  int                    gridSize_ = 1;
};

//! Stores one candidate's similarity to the source.
struct PairSimilarityOp {
  float* similarity;
  int    target;

  using State = float;
  __device__ bool  skip(const int candidate) const { return candidate != target; }
  __device__ State start(const int /*candidate*/) const { return 0.0F; }
  __device__ void  visit(State& state, const int /*ordinal*/, const bool /*self*/, const float distance) const {
    state = 1.0F - distance;
  }
  __device__ void finish(const int /*candidate*/, const State state) const { *similarity = state; }
};

}  // namespace

float aapSimilarityGpu(const RDKit::ROMol& left,
                       const RDKit::ROMol& right,
                       const AapOptions&   options,
                       cudaStream_t        stream) {
  validateOptions(options);
  AapDistanceProvider     provider({&left, &right}, options, stream);
  AsyncDevicePtr<int>     source(0, stream);
  AsyncDevicePtr<float>   similarity(0.0F, stream);
  PinnedHostVector<float> similarityHost(1);
  provider.accumulateDistances(source.data(), 1, PairSimilarityOp{similarity.data(), 1}, stream);
  cudaCheckError(
    cudaMemcpyAsync(similarityHost.data(), similarity.data(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  cudaCheckError(cudaStreamSynchronize(stream));
  return similarityHost[0];
}

PickerResult aapLeader(const std::vector<const RDKit::ROMol*>& molecules,
                       const double                            cutoff,
                       const AapOptions&                       options,
                       const int                               pickSize,
                       const std::vector<int>&                 firstPicks,
                       cudaStream_t                            stream) {
  validateOptions(options);
  detail::validateUnitCutoff(cutoff);
  AapDistanceProvider provider(molecules, options, stream);
  return detail::leaderPick(provider, static_cast<float>(cutoff), pickSize, firstPicks, nullptr, stream);
}

PickerResult aapMaxMin(const std::vector<const RDKit::ROMol*>& molecules,
                       const int                               pickSize,
                       const AapOptions&                       options,
                       const std::vector<int>&                 firstPicks,
                       const int                               seed,
                       const double                            threshold,
                       cudaStream_t                            stream) {
  validateOptions(options);
  detail::validateMaxMinThreshold(threshold, 1.0);
  AapDistanceProvider provider(molecules, options, stream);
  return detail::maxMinPick(provider, pickSize, firstPicks, seed, static_cast<float>(threshold), stream);
}

ClusteringResult aapDise(const std::vector<const RDKit::ROMol*>& molecules,
                         const double                            cutoff,
                         const AapOptions&                       options,
                         const bool                              nearestAssignment,
                         cudaStream_t                            stream) {
  validateOptions(options);
  detail::validateUnitCutoff(cutoff);
  AapDistanceProvider provider(molecules, options, stream);
  return detail::diseCluster(provider, static_cast<float>(cutoff), nearestAssignment, stream);
}

}  // namespace nvMolKit
