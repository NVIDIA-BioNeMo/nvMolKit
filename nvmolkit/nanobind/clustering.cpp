// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <GraphMol/ROMol.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "nvmolkit/nanobind/array_helpers.h"
#include "nvmolkit/nanobind/python_utils.h"
#include "src/aap.h"
#include "src/bitbirch.h"
#include "src/butina.h"
#include "src/diversity_pickers.h"
#include "src/kmeans.h"
#include "src/utils/device.h"

namespace {

namespace nb = nanobind;
using nvMolKit::nanobind_bindings::castArgument;
using namespace nb::literals;
using nvMolKit::nanobind_bindings::getSpanFromDictElems;
using nvMolKit::nanobind_bindings::makePyArray;

template <typename T> nb::object owned(std::unique_ptr<T> array) {
  return nb::cast(std::move(array));
}

template <typename T> nb::list vectorToList(const std::vector<T>& values) {
  nb::list list;
  for (const auto& value : values) {
    list.append(value);
  }
  return list;
}

nb::object wrapButinaResult(nvMolKit::ButinaResult& result, const int numItems, const bool returnCentroids) {
  auto clusterArray = makePyArray(result.clusterIds, nb::make_tuple(numItems));
  if (!returnCentroids) {
    return owned(std::move(clusterArray));
  }

  auto centroidArray = makePyArray(result.centroids, nb::make_tuple(result.numClusters));
  return nb::make_tuple(owned(std::move(clusterArray)), owned(std::move(centroidArray)));
}

nb::tuple wrapClusteringResult(const nvMolKit::ClusteringResult& result, const bool deviceOutput, cudaStream_t stream) {
  if (!deviceOutput) {
    return nb::make_tuple(vectorToList(result.clusterIds),
                          vectorToList(result.centroids),
                          vectorToList(result.clusterSizes));
  }

  nvMolKit::AsyncDeviceVector<int>          clusterIds(result.clusterIds.size(), stream);
  nvMolKit::AsyncDeviceVector<int>          centroids(result.centroids.size(), stream);
  nvMolKit::AsyncDeviceVector<std::int64_t> clusterSizes(result.clusterSizes.size(), stream);
  clusterIds.copyFromHost(result.clusterIds);
  centroids.copyFromHost(result.centroids);
  clusterSizes.copyFromHost(result.clusterSizes);
  // The source vectors are pageable and go out of scope when this binding
  // returns, so complete these small staging copies before releasing them.
  nvMolKit::checkReturnCode<true>(cudaStreamSynchronize(stream), __FILE__, __LINE__);

  const auto sizesShape = nb::make_tuple(clusterSizes.size());
  return nb::make_tuple(owned(makePyArray(clusterIds)),
                        owned(makePyArray(centroids)),
                        owned(makePyArray(clusterSizes, sizesShape)));
}

nb::tuple wrapPickerResult(nvMolKit::PickerResult& result) {
  return nb::make_tuple(owned(makePyArray(result.indices)), result.lastDistance);
}

cudaStream_t requireStream(const std::uintptr_t streamPointer) {
  auto stream = nvMolKit::acquireExternalStream(streamPointer);
  if (!stream) {
    throw std::invalid_argument("Invalid CUDA stream");
  }
  return *stream;
}

void* dataPointer(const nb::dict& interface) {
  const nb::tuple data = nb::cast<nb::tuple>(interface["data"]);
  return reinterpret_cast<void*>(nb::cast<std::size_t>(data[0]));
}

struct MatrixInput {
  std::variant<cuda::std::span<const float>, cuda::std::span<const double>> distances;
  int                                                                       numItems;
};

//! Parses a float32 or float64 square matrix from its CUDA array interface.
MatrixInput parseDistanceMatrix(const nb::dict& matrix) {
  const nb::tuple   shape    = nb::cast<nb::tuple>(matrix["shape"]);
  const std::string typestr  = nb::cast<std::string>(matrix["typestr"]);
  const int         numItems = nb::cast<int>(shape[0]);
  void*             pointer  = dataPointer(matrix);
  if (typestr == "<f4") {
    return {getSpanFromDictElems<float>(pointer, shape), numItems};
  }
  if (typestr == "<f8") {
    return {getSpanFromDictElems<double>(pointer, shape), numItems};
  }
  throw std::invalid_argument("distance_matrix must have dtype float32 or float64");
}

struct FingerprintInput {
  cuda::std::span<const std::uint32_t> fingerprints;
  int                                  numItems;
  int                                  numWords;
};

FingerprintInput parseFingerprints(const nb::dict& fingerprints) {
  const nb::tuple shape = nb::cast<nb::tuple>(fingerprints["shape"]);
  return {getSpanFromDictElems<std::uint32_t>(dataPointer(fingerprints), shape),
          nb::cast<int>(shape[0]),
          nb::cast<int>(shape[1])};
}

//! Converts molecules for AAP, keeping None as nullptr so AAP can report every invalid input together.
std::vector<const RDKit::ROMol*> moleculePointers(const nb::tuple& molecules) {
  std::vector<const RDKit::ROMol*> result;
  result.reserve(nb::len(molecules));
  for (const nb::handle molecule : molecules) {
    result.push_back(molecule.is_none() ? nullptr : castArgument<const RDKit::ROMol*>(molecule));
  }
  return result;
}

std::vector<int> extractIndices(const nb::object& values) {
  const std::size_t count = nb::len(values);
  std::vector<int>  result;
  result.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    result.push_back(castArgument<int>(values[nb::int_(index)]));
  }
  return result;
}

nvMolKit::FingerprintSimilarityMetric parseFingerprintMetric(const std::string& metric) {
  if (metric == "tanimoto") {
    return nvMolKit::FingerprintSimilarityMetric::Tanimoto;
  }
  if (metric == "cosine") {
    return nvMolKit::FingerprintSimilarityMetric::Cosine;
  }
  throw std::invalid_argument("metric must be one of ['tanimoto', 'cosine']");
}

nvMolKit::AapOptions aapOptions(const int   maxPathLength,
                                const int   histogramBins,
                                const int   sinkhornIterations,
                                const float sinkhornTemperature,
                                const int   numThreads) {
  return nvMolKit::AapOptions{maxPathLength, histogramBins, sinkhornIterations, sinkhornTemperature, numThreads};
}

//! Returns (labels, centroids); centroids is None unless requested.
nb::tuple bitBirch(const nb::dict&      fingerprints,
                   const double         threshold,
                   const int            branchingFactor,
                   const int            batchSize,
                   const bool           returnCentroids,
                   const std::uintptr_t streamPointer) {
  const auto                stream = requireStream(streamPointer);
  const auto                input  = parseFingerprints(fingerprints);
  nvMolKit::BitBirchOptions options;
  options.branchingFactor = branchingFactor;
  options.batchSize       = batchSize;
  options.returnCentroids = returnCentroids;
  auto result = nvMolKit::bitBirchGpu(input.fingerprints, input.numItems, input.numWords, threshold, options, stream);
  nb::object labels    = owned(makePyArray(result.clusterIds, nb::make_tuple(input.numItems)));
  nb::object centroids = nb::none();
  if (returnCentroids) {
    centroids = owned(makePyArray(result.centroids, nb::make_tuple(result.numClusters, result.numWords)));
  }
  return nb::make_tuple(labels, centroids);
}

nvMolKit::KMeansMetric parseKMeansMetric(const std::string& metric) {
  if (metric == "cosine") {
    return nvMolKit::KMeansMetric::Cosine;
  }
  if (metric == "tanimoto") {
    return nvMolKit::KMeansMetric::Tanimoto;
  }
  throw std::invalid_argument("metric must be one of ['tanimoto', 'cosine']");
}

nvMolKit::KMeansInit parseKMeansInit(const std::string& init) {
  if (init == "random") {
    return nvMolKit::KMeansInit::Random;
  }
  if (init == "maxmin") {
    return nvMolKit::KMeansInit::MaxMin;
  }
  if (init == "k-means++") {
    return nvMolKit::KMeansInit::KMeansPlusPlus;
  }
  throw std::invalid_argument("init must be one of ['k-means++', 'random', 'maxmin']");
}

//! Device pointer of a float32 (numClusters, numBits) center matrix.
const float* parseCenters(const nb::dict& centers, const int numClusters, const int numBits) {
  const nb::tuple   shape = nb::cast<nb::tuple>(centers["shape"]);
  const std::string type  = nb::cast<std::string>(centers["typestr"]);
  if (type != "<f4" || nb::len(shape) != 2 || nb::cast<int>(shape[0]) != numClusters ||
      nb::cast<int>(shape[1]) != numBits) {
    throw std::invalid_argument("centers must be a float32 matrix of shape (n_clusters, num_words * 32)");
  }
  return static_cast<const float*>(dataPointer(centers));
}

}  // namespace

NB_MODULE(_clustering, module) {
  nvMolKit::nanobind_bindings::requireRdkitTypes();
  module.def("bitbirch",
             &bitBirch,
             "fingerprints"_a,
             "threshold"_a,
             "branching_factor"_a = 1024,
             "batch_size"_a       = 1024,
             "return_centroids"_a = false,
             "stream"_a           = 0);

  // AAP reports every invalid molecule at once as ValueError(message, {category: [indices]}).
  nb::register_exception_translator([](const std::exception_ptr& exception, void*) {
    try {
      std::rethrow_exception(exception);
    } catch (const nvMolKit::AapInvalidMoleculesError& error) {
      nb::dict indices;
      indices["none"]             = vectorToList(error.none);
      indices["empty"]            = vectorToList(error.empty);
      indices["too_many_atoms"]   = vectorToList(error.tooManyAtoms);
      indices["unsupported_bond"] = vectorToList(error.unsupportedBonds);
      const nb::tuple arguments   = nb::make_tuple(std::string(error.what()), indices);
      PyErr_SetObject(PyExc_ValueError, arguments.ptr());
    }
  });

  module.def(
    "aap_similarity",
    [](const RDKit::ROMol&  left,
       const RDKit::ROMol&  right,
       const int            maxPathLength,
       const int            histogramBins,
       const int            sinkhornIterations,
       const float          sinkhornTemperature,
       const std::uintptr_t streamPointer,
       const int            numThreads) {
      const auto options =
        aapOptions(maxPathLength, histogramBins, sinkhornIterations, sinkhornTemperature, numThreads);
      const auto stream = requireStream(streamPointer);

      const nb::gil_scoped_release release;
      return nvMolKit::aapSimilarityGpu(left, right, options, stream);
    },
    "left"_a,
    "right"_a,
    "max_path_length"_a      = 7,
    "histogram_bins"_a       = 2048,
    "sinkhorn_iterations"_a  = 8,
    "sinkhorn_temperature"_a = 0.104F,
    "stream"_a               = 0,
    "num_threads"_a          = -1);

  module.def(
    "aap_leader",
    [](const nb::list&      molecules,
       const double         cutoff,
       const int            pickSize,
       const nb::object&    firstPicks,
       const int            maxPathLength,
       const int            histogramBins,
       const int            sinkhornIterations,
       const float          sinkhornTemperature,
       const int            numThreads,
       const std::uintptr_t streamPointer) {
      const auto stream = requireStream(streamPointer);
      const auto options =
        aapOptions(maxPathLength, histogramBins, sinkhornIterations, sinkhornTemperature, numThreads);
      // Keeps every molecule alive while the GIL is released, even if the caller's list changes.
      const nb::tuple heldMolecules = nvMolKit::nanobind_bindings::holdSequence(molecules);
      const auto      mols          = moleculePointers(heldMolecules);
      const auto      picks         = extractIndices(firstPicks);
      auto            result        = [&] {
        const nb::gil_scoped_release release;
        return nvMolKit::aapLeader(mols, cutoff, options, pickSize, picks, stream);
      }();
      return wrapPickerResult(result);
    },
    "molecules"_a,
    "cutoff"_a,
    "pick_size"_a,
    "first_picks"_a,
    "max_path_length"_a,
    "histogram_bins"_a,
    "sinkhorn_iterations"_a,
    "sinkhorn_temperature"_a,
    "num_threads"_a,
    "stream"_a);

  module.def(
    "aap_maxmin",
    [](const nb::list&      molecules,
       const int            pickSize,
       const nb::object&    firstPicks,
       const int            seed,
       const double         threshold,
       const int            maxPathLength,
       const int            histogramBins,
       const int            sinkhornIterations,
       const float          sinkhornTemperature,
       const int            numThreads,
       const std::uintptr_t streamPointer) {
      const auto stream = requireStream(streamPointer);
      const auto options =
        aapOptions(maxPathLength, histogramBins, sinkhornIterations, sinkhornTemperature, numThreads);
      // Keeps every molecule alive while the GIL is released, even if the caller's list changes.
      const nb::tuple heldMolecules = nvMolKit::nanobind_bindings::holdSequence(molecules);
      const auto      mols          = moleculePointers(heldMolecules);
      const auto      picks         = extractIndices(firstPicks);
      auto            result        = [&] {
        const nb::gil_scoped_release release;
        return nvMolKit::aapMaxMin(mols, pickSize, options, picks, seed, threshold, stream);
      }();
      return wrapPickerResult(result);
    },
    "molecules"_a,
    "pick_size"_a,
    "first_picks"_a,
    "seed"_a,
    "threshold"_a,
    "max_path_length"_a,
    "histogram_bins"_a,
    "sinkhorn_iterations"_a,
    "sinkhorn_temperature"_a,
    "num_threads"_a,
    "stream"_a);

  module.def(
    "aap_dise",
    [](const nb::list&      molecules,
       const double         cutoff,
       const bool           nearestAssignment,
       const int            maxPathLength,
       const int            histogramBins,
       const int            sinkhornIterations,
       const float          sinkhornTemperature,
       const int            numThreads,
       const bool           deviceOutput,
       const std::uintptr_t streamPointer) {
      const auto stream = requireStream(streamPointer);
      const auto options =
        aapOptions(maxPathLength, histogramBins, sinkhornIterations, sinkhornTemperature, numThreads);
      // Keeps every molecule alive while the GIL is released, even if the caller's list changes.
      const nb::tuple heldMolecules = nvMolKit::nanobind_bindings::holdSequence(molecules);
      const auto      mols          = moleculePointers(heldMolecules);
      auto            result        = [&] {
        const nb::gil_scoped_release release;
        return nvMolKit::aapDise(mols, cutoff, options, nearestAssignment, stream);
      }();
      return wrapClusteringResult(result, deviceOutput, stream);
    },
    "molecules"_a,
    "cutoff"_a,
    "nearest_assignment"_a,
    "max_path_length"_a,
    "histogram_bins"_a,
    "sinkhorn_iterations"_a,
    "sinkhorn_temperature"_a,
    "num_threads"_a,
    "device_output"_a,
    "stream"_a);

  module.def(
    "leader",
    [](const nb::dict&      distanceMatrix,
       const double         cutoff,
       const int            pickSize,
       const nb::object&    firstPicks,
       const std::uintptr_t streamPointer) {
      const auto input  = parseDistanceMatrix(distanceMatrix);
      auto       result = std::visit(
        [&](const auto distances) {
          return nvMolKit::leaderFromDistanceMatrix(distances,
                                                    input.numItems,
                                                    cutoff,
                                                    pickSize,
                                                    extractIndices(firstPicks),
                                                    requireStream(streamPointer));
        },
        input.distances);
      return wrapPickerResult(result);
    },
    "distance_matrix"_a,
    "cutoff"_a,
    "pick_size"_a,
    "first_picks"_a,
    "stream"_a);

  module.def(
    "fused_leader",
    [](const nb::dict&      fingerprints,
       const double         cutoff,
       const std::string&   metric,
       const int            pickSize,
       const nb::object&    firstPicks,
       const std::uintptr_t streamPointer) {
      const auto input  = parseFingerprints(fingerprints);
      auto       result = nvMolKit::fusedLeaderGpu(input.fingerprints,
                                             input.numItems,
                                             input.numWords,
                                             cutoff,
                                             parseFingerprintMetric(metric),
                                             pickSize,
                                             extractIndices(firstPicks),
                                             requireStream(streamPointer));
      return wrapPickerResult(result);
    },
    "fingerprints"_a,
    "cutoff"_a,
    "metric"_a,
    "pick_size"_a,
    "first_picks"_a,
    "stream"_a);

  module.def(
    "maxmin",
    [](const nb::dict&      distanceMatrix,
       const int            pickSize,
       const nb::object&    firstPicks,
       const int            seed,
       const double         threshold,
       const std::uintptr_t streamPointer) {
      const auto input  = parseDistanceMatrix(distanceMatrix);
      auto       result = std::visit(
        [&](const auto distances) {
          return nvMolKit::maxMinFromDistanceMatrix(distances,
                                                    input.numItems,
                                                    pickSize,
                                                    extractIndices(firstPicks),
                                                    seed,
                                                    threshold,
                                                    requireStream(streamPointer));
        },
        input.distances);
      return wrapPickerResult(result);
    },
    "distance_matrix"_a,
    "pick_size"_a,
    "first_picks"_a,
    "seed"_a,
    "threshold"_a,
    "stream"_a);

  module.def(
    "fused_maxmin",
    [](const nb::dict&      fingerprints,
       const int            pickSize,
       const std::string&   metric,
       const nb::object&    firstPicks,
       const int            seed,
       const double         threshold,
       const std::uintptr_t streamPointer) {
      const auto input  = parseFingerprints(fingerprints);
      auto       result = nvMolKit::fusedMaxMinGpu(input.fingerprints,
                                             input.numItems,
                                             input.numWords,
                                             pickSize,
                                             parseFingerprintMetric(metric),
                                             extractIndices(firstPicks),
                                             seed,
                                             threshold,
                                             requireStream(streamPointer));
      return wrapPickerResult(result);
    },
    "fingerprints"_a,
    "pick_size"_a,
    "metric"_a,
    "first_picks"_a,
    "seed"_a,
    "threshold"_a,
    "stream"_a);

  module.def(
    "dise",
    [](const nb::dict&      distanceMatrix,
       const double         cutoff,
       const bool           nearestAssignment,
       const bool           deviceOutput,
       const std::uintptr_t streamPointer) {
      const auto stream = requireStream(streamPointer);
      const auto input  = parseDistanceMatrix(distanceMatrix);
      auto       result = std::visit(
        [&](const auto distances) {
          return nvMolKit::diseFromDistanceMatrix(distances, input.numItems, cutoff, nearestAssignment, stream);
        },
        input.distances);
      return wrapClusteringResult(result, deviceOutput, stream);
    },
    "distance_matrix"_a,
    "cutoff"_a,
    "nearest_assignment"_a,
    "device_output"_a,
    "stream"_a);

  module.def(
    "fused_dise",
    [](const nb::dict&      fingerprints,
       const double         cutoff,
       const std::string&   metric,
       const bool           nearestAssignment,
       const bool           deviceOutput,
       const std::uintptr_t streamPointer) {
      const auto stream = requireStream(streamPointer);
      const auto input  = parseFingerprints(fingerprints);
      return wrapClusteringResult(nvMolKit::fusedDiseGpu(input.fingerprints,
                                                         input.numItems,
                                                         input.numWords,
                                                         cutoff,
                                                         parseFingerprintMetric(metric),
                                                         nearestAssignment,
                                                         stream),
                                  deviceOutput,
                                  stream);
    },
    "fingerprints"_a,
    "cutoff"_a,
    "metric"_a,
    "nearest_assignment"_a,
    "device_output"_a,
    "stream"_a);

  module.def(
    "butina",
    [](const nb::dict&      distanceMatrix,
       const double         cutoff,
       const int            neighborlistMaxSize,
       const bool           returnCentroids,
       const bool           reordering,
       const std::uintptr_t streamPointer) {
      const auto      stream     = requireStream(streamPointer);
      const nb::tuple shape      = nb::cast<nb::tuple>(distanceMatrix["shape"]);
      const int       matrixSize = nb::cast<int>(shape[0]);
      const auto      matrix     = getSpanFromDictElems<double>(dataPointer(distanceMatrix), shape);
      auto            result     = nvMolKit::butinaFromDistanceMatrix(matrix,
                                                       matrixSize,
                                                       cutoff,
                                                       neighborlistMaxSize,
                                                       returnCentroids,
                                                       reordering,
                                                       stream);
      return wrapButinaResult(result, matrixSize, returnCentroids);
    },
    "distance_matrix"_a,
    "cutoff"_a,
    "neighborlist_max_size"_a = 64,
    "return_centroids"_a      = false,
    "reordering"_a            = true,
    "stream"_a                = 0);

  module.def(
    "fused_butina",
    [](const nb::dict&      fingerprints,
       const double         cutoff,
       const bool           returnCentroids,
       const std::string&   metric,
       const std::uintptr_t streamPointer) {
      const auto      stream = requireStream(streamPointer);
      const nb::tuple shape  = nb::cast<nb::tuple>(fingerprints["shape"]);
      if (nb::len(shape) != 2) {
        throw std::invalid_argument("fingerprints must be a 2D matrix");
      }
      const int  numItems = nb::cast<int>(shape[0]);
      const int  numWords = nb::cast<int>(shape[1]);
      const auto bits     = getSpanFromDictElems<std::uint32_t>(dataPointer(fingerprints), shape);
      auto       result   = nvMolKit::fusedButinaGpu(bits,
                                             numItems,
                                             numWords,
                                             cutoff,
                                             parseFingerprintMetric(metric),
                                             returnCentroids,
                                             stream);
      return wrapButinaResult(result, numItems, returnCentroids);
    },
    "fingerprints"_a,
    "cutoff"_a,
    "return_centroids"_a = false,
    "metric"_a           = "tanimoto",
    "stream"_a           = 0);

  module.def(
    "kmeans_fit",
    [](const nb::dict&      fingerprints,
       const nb::object&    centers,
       const std::string&   init,
       const int            numClusters,
       const std::string&   metric,
       const int            maxIter,
       const double         tol,
       const std::uint64_t  seed,
       const std::uintptr_t streamPointer) {
      const auto              stream = requireStream(streamPointer);
      const auto              input  = parseFingerprints(fingerprints);
      nvMolKit::KMeansOptions options;
      options.numClusters = numClusters;
      options.metric      = parseKMeansMetric(metric);
      options.maxIter     = maxIter;
      options.tol         = tol;
      nvMolKit::AsyncDeviceVector<float> initial;
      if (centers.is_none()) {
        // Initialize here so the fit adopts the initial centers instead of copying them (k x bits x 4 bytes).
        const auto rows = nvMolKit::kmeansInitGpu(input.fingerprints,
                                                  input.numItems,
                                                  input.numWords,
                                                  numClusters,
                                                  options.metric,
                                                  parseKMeansInit(init),
                                                  seed,
                                                  stream);
        initial = nvMolKit::kmeansCentersFromRows(input.fingerprints, input.numWords, rows, options.metric, stream);
      } else {
        const float* given = parseCenters(nb::cast<nb::dict>(centers), numClusters, input.numWords * 32);
        initial =
          nvMolKit::AsyncDeviceVector<float>(static_cast<std::size_t>(numClusters) * input.numWords * 32, stream);
        nvMolKit::checkReturnCode<true>(
          cudaMemcpyAsync(initial.data(), given, sizeof(float) * initial.size(), cudaMemcpyDeviceToDevice, stream),
          __FILE__,
          __LINE__);
      }
      auto result =
        nvMolKit::kmeansFitGpu(input.fingerprints, input.numItems, input.numWords, std::move(initial), options, stream);
      return nb::make_tuple(owned(makePyArray(result.labels)),
                            owned(makePyArray(result.centers, nb::make_tuple(numClusters, input.numWords * 32))),
                            owned(makePyArray(result.clusterSizes, nb::make_tuple(numClusters))),
                            result.inertia,
                            result.numIterations,
                            result.reseeded);
    },
    "fingerprints"_a,
    "centers"_a.none(),
    "init"_a,
    "n_clusters"_a,
    "metric"_a,
    "max_iter"_a,
    "tol"_a,
    "seed"_a,
    "stream"_a);

  module.def(
    "kmeans_assign",
    [](const nb::dict&      fingerprints,
       const nb::dict&      centers,
       const int            numClusters,
       const std::string&   metric,
       const std::uintptr_t streamPointer) {
      const auto                         stream = requireStream(streamPointer);
      const auto                         input  = parseFingerprints(fingerprints);
      nvMolKit::AsyncDeviceVector<int>   labels(input.numItems, stream);
      nvMolKit::AsyncDeviceVector<float> distances(input.numItems, stream);
      nvMolKit::kmeansAssignGpu(input.fingerprints,
                                input.numItems,
                                input.numWords,
                                parseCenters(centers, numClusters, input.numWords * 32),
                                numClusters,
                                parseKMeansMetric(metric),
                                labels.data(),
                                distances.data(),
                                stream);
      return nb::make_tuple(owned(makePyArray(labels)), owned(makePyArray(distances)));
    },
    "fingerprints"_a,
    "centers"_a,
    "n_clusters"_a,
    "metric"_a,
    "stream"_a);
}
