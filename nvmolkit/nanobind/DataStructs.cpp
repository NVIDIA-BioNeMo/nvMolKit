// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nvmolkit/nanobind/array_helpers.h"
#include "nvmolkit/nanobind/python_utils.h"
#include "src/fingerprint_search.h"
#include "src/similarity.h"
#include "src/utils/cuda_error_check.h"
#include "src/utils/device.h"

namespace {

namespace nb = nanobind;
using namespace nb::literals;
using nvMolKit::nanobind_bindings::getSpanFromDictElems;

template <typename ComputeFn>
nb::ndarray<nb::numpy, double, nb::ndim<2>> crossSimilarityCPUFromRawBuffers(const nb::dict& bitsOne,
                                                                             const nb::dict& bitsTwo,
                                                                             ComputeFn       compute,
                                                                             cudaStream_t    stream) {
  const nb::tuple   shapeOne   = nb::cast<nb::tuple>(bitsOne["shape"]);
  const nb::tuple   shapeTwo   = nb::cast<nb::tuple>(bitsTwo["shape"]);
  const std::size_t numMolsOne = nb::cast<std::size_t>(shapeOne[0]);
  const std::size_t numMolsTwo = nb::cast<std::size_t>(shapeTwo[0]);
  const std::size_t numWords   = nb::cast<std::size_t>(shapeOne[1]);
  if (numWords != nb::cast<std::size_t>(shapeTwo[1])) {
    throw std::invalid_argument("Shape of bitsOne and bitsTwo dim 1 must be the same");
  }

  const auto dataOne = nb::cast<nb::tuple>(bitsOne["data"]);
  const auto dataTwo = nb::cast<nb::tuple>(bitsTwo["data"]);
  const auto ptrOne  = nb::cast<std::size_t>(dataOne[0]);
  const auto ptrTwo  = nb::cast<std::size_t>(dataTwo[0]);
  const auto spanOne = getSpanFromDictElems<std::uint32_t>(reinterpret_cast<void*>(ptrOne), shapeOne);
  const auto spanTwo = getSpanFromDictElems<std::uint32_t>(reinterpret_cast<void*>(ptrTwo), shapeTwo);
  // The Python caller owns the input buffers for the duration of the call.
  auto       values  = [&] {
    const nb::gil_scoped_release release;
    return std::make_unique<std::vector<double>>(compute(spanOne, spanTwo, static_cast<int>(numWords * 32), stream));
  }();
  double* const data = values->data();
  nb::capsule   owner(values.get(), [](void* pointer) noexcept { delete static_cast<std::vector<double>*>(pointer); });
  values.release();
  return nb::ndarray<nb::numpy, double, nb::ndim<2>>(data, {numMolsOne, numMolsTwo}, owner);
}

template <typename ComputeFn>
std::unique_ptr<nvMolKit::nanobind_bindings::PyArray> crossSimilarityGPUFromRawBuffers(const nb::dict& bitsOne,
                                                                                       const nb::dict& bitsTwo,
                                                                                       ComputeFn       compute,
                                                                                       cudaStream_t    stream) {
  const nb::tuple   shapeOne = nb::cast<nb::tuple>(bitsOne["shape"]);
  const nb::tuple   shapeTwo = nb::cast<nb::tuple>(bitsTwo["shape"]);
  const std::size_t numWords = nb::cast<std::size_t>(shapeOne[1]);
  if (numWords != nb::cast<std::size_t>(shapeTwo[1])) {
    throw std::invalid_argument("Shape of bitsOne and bitsTwo dim 1 must be the same");
  }

  const std::size_t numMolsOne = nb::cast<std::size_t>(shapeOne[0]);
  const std::size_t numMolsTwo = nb::cast<std::size_t>(shapeTwo[0]);
  const auto        dataOne    = nb::cast<nb::tuple>(bitsOne["data"]);
  const auto        dataTwo    = nb::cast<nb::tuple>(bitsTwo["data"]);
  const auto        ptrOne     = nb::cast<std::size_t>(dataOne[0]);
  const auto        ptrTwo     = nb::cast<std::size_t>(dataTwo[0]);
  const auto        spanOne    = getSpanFromDictElems<std::uint32_t>(reinterpret_cast<void*>(ptrOne), shapeOne);
  const auto        spanTwo    = getSpanFromDictElems<std::uint32_t>(reinterpret_cast<void*>(ptrTwo), shapeTwo);
  auto              result     = compute(spanOne, spanTwo, static_cast<int>(numWords * 32), stream);
  return nvMolKit::nanobind_bindings::makePyArray(result, nb::make_tuple(numMolsOne, numMolsTwo));
}

cudaStream_t getStream(const std::uintptr_t streamPointer) {
  auto stream = nvMolKit::acquireExternalStream(streamPointer);
  if (!stream) {
    throw std::invalid_argument("Invalid CUDA stream");
  }
  return *stream;
}

// The cudaCheckError macros call checkReturnCode unqualified.
using nvMolKit::checkReturnCode;

// Python view of FingerprintSearchIndex. Fingerprints arrive as __cuda_array_interface__ dicts of shape (n, words).
class PyFingerprintSearchIndex {
 public:
  PyFingerprintSearchIndex(const nb::dict& bits, const std::string& metric, const std::uintptr_t streamPointer)
      : buildStream_(getStream(streamPointer)),
        index_(spanFromDict(bits), rowsFromDict(bits), wordsFromDict(bits), parseMetric(metric), buildStream_) {}

  PyFingerprintSearchIndex(const PyFingerprintSearchIndex&)            = delete;
  PyFingerprintSearchIndex& operator=(const PyFingerprintSearchIndex&) = delete;

  // The index frees its buffers on the build stream. Order those frees after every search on other streams, which may
  // still be running when Python drops the index.
  ~PyFingerprintSearchIndex() {
    for (const auto& [stream, event] : searchEvents_) {
      cudaCheckErrorNoThrow(cudaStreamWaitEvent(buildStream_, event.event()));
    }
  }

  nb::tuple search(const nb::dict&      queries,
                   const int            k,
                   const double         threshold,
                   const bool           prune,
                   const std::uintptr_t streamPointer) {
    if (wordsFromDict(queries) != index_.numWords()) {
      throw std::invalid_argument("Queries must have the same number of fingerprint words as the index");
    }
    const int    numQueries = rowsFromDict(queries);
    cudaStream_t stream     = getStream(streamPointer);
    auto         result     = index_.search(spanFromDict(queries), numQueries, k, threshold, prune, stream);
    recordSearch(stream);
    return toTuple(result, numQueries, k);
  }

  nb::tuple searchSelf(const int k, const double threshold, const bool prune, const std::uintptr_t streamPointer) {
    cudaStream_t stream = getStream(streamPointer);
    auto         result = index_.searchSelf(k, threshold, prune, stream);
    recordSearch(stream);
    return toTuple(result, index_.size(), k);
  }

  [[nodiscard]] int size() const { return index_.size(); }
  [[nodiscard]] int numWords() const { return index_.numWords(); }

 private:
  // Re-recording a stream's event captures all of that stream's searches so far.
  void recordSearch(cudaStream_t stream) {
    if (stream == buildStream_) {
      return;
    }
    auto it = std::find_if(searchEvents_.begin(), searchEvents_.end(), [stream](const auto& entry) {
      return entry.first == stream;
    });
    if (it == searchEvents_.end()) {
      searchEvents_.emplace_back(stream, nvMolKit::ScopedCudaEvent());
      it = std::prev(searchEvents_.end());
    }
    cudaCheckError(cudaEventRecord(it->second.event(), stream));
  }

  static nvMolKit::FingerprintSimilarityMetric parseMetric(const std::string& metric) {
    if (metric == "tanimoto") {
      return nvMolKit::FingerprintSimilarityMetric::Tanimoto;
    }
    if (metric == "cosine") {
      return nvMolKit::FingerprintSimilarityMetric::Cosine;
    }
    throw std::invalid_argument("metric must be 'tanimoto' or 'cosine'");
  }

  static int rowsFromDict(const nb::dict& bits) {
    const nb::tuple   shape   = nb::cast<nb::tuple>(bits["shape"]);
    const std::size_t numRows = nb::cast<std::size_t>(shape[0]);
    if (numRows > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("At most 2^31 - 1 fingerprints are supported");
    }
    return static_cast<int>(numRows);
  }

  static int wordsFromDict(const nb::dict& bits) {
    const nb::tuple shape = nb::cast<nb::tuple>(bits["shape"]);
    return static_cast<int>(nb::cast<std::size_t>(shape[1]));
  }

  static cuda::std::span<const std::uint32_t> spanFromDict(const nb::dict& bits) {
    const nb::tuple   shape   = nb::cast<nb::tuple>(bits["shape"]);
    const nb::tuple   data    = nb::cast<nb::tuple>(bits["data"]);
    const std::size_t pointer = nb::cast<std::size_t>(data[0]);
    return getSpanFromDictElems<std::uint32_t>(reinterpret_cast<void*>(pointer), shape);
  }

  static nb::tuple toTuple(nvMolKit::FingerprintSearchResult& result, const int numRows, const int k) {
    auto scores  = nvMolKit::nanobind_bindings::makePyArray(result.scores, nb::make_tuple(numRows, k));
    auto indices = nvMolKit::nanobind_bindings::makePyArray(result.indices, nb::make_tuple(numRows, k));
    return nb::make_tuple(nb::cast(std::move(scores)), nb::cast(std::move(indices)));
  }

  cudaStream_t                                                    buildStream_;
  std::vector<std::pair<cudaStream_t, nvMolKit::ScopedCudaEvent>> searchEvents_;
  nvMolKit::FingerprintSearchIndex                                index_;
};

}  // namespace

NB_MODULE(_DataStructs, module) {
  nvMolKit::nanobind_bindings::requireRdkitTypes();
  nb::module_::import_("nvmolkit._arrayHelpers");
  module.def(
    "CrossTanimotoSimilarityRawBuffers",
    [](const nb::dict& bitsOne, const nb::dict& bitsTwo, const std::uintptr_t streamPointer) {
      return crossSimilarityGPUFromRawBuffers(
        bitsOne,
        bitsTwo,
        [](const auto& one, const auto& two, const int fpSize, const cudaStream_t stream) {
          return nvMolKit::crossTanimotoSimilarityGpuResult(one, two, fpSize, stream);
        },
        getStream(streamPointer));
    },
    "bitsOne"_a,
    "bitsTwo"_a,
    "stream"_a = 0);
  module.def(
    "CrossCosineSimilarityRawBuffers",
    [](const nb::dict& bitsOne, const nb::dict& bitsTwo, const std::uintptr_t streamPointer) {
      return crossSimilarityGPUFromRawBuffers(
        bitsOne,
        bitsTwo,
        [](const auto& one, const auto& two, const int fpSize, const cudaStream_t stream) {
          return nvMolKit::crossCosineSimilarityGpuResult(one, two, fpSize, stream);
        },
        getStream(streamPointer));
    },
    "bitsOne"_a,
    "bitsTwo"_a,
    "stream"_a = 0);
  module.def(
    "CrossTanimotoSimilarityCPURawBuffers",
    [](const nb::dict& bitsOne, const nb::dict& bitsTwo, const std::uintptr_t streamPointer) {
      return crossSimilarityCPUFromRawBuffers(
        bitsOne,
        bitsTwo,
        [](const auto& one, const auto& two, const int fpSize, const cudaStream_t stream) {
          return nvMolKit::crossTanimotoSimilarityCPUResult(one, two, fpSize, {}, stream);
        },
        getStream(streamPointer));
    },
    "bitsOne"_a,
    "bitsTwo"_a,
    "stream"_a = 0);
  module.def(
    "CrossCosineSimilarityCPURawBuffers",
    [](const nb::dict& bitsOne, const nb::dict& bitsTwo, const std::uintptr_t streamPointer) {
      return crossSimilarityCPUFromRawBuffers(
        bitsOne,
        bitsTwo,
        [](const auto& one, const auto& two, const int fpSize, const cudaStream_t stream) {
          return nvMolKit::crossCosineSimilarityCPUResult(one, two, fpSize, {}, stream);
        },
        getStream(streamPointer));
    },
    "bitsOne"_a,
    "bitsTwo"_a,
    "stream"_a = 0);

  nb::class_<PyFingerprintSearchIndex>(module, "FingerprintSearchIndex")
    .def(nb::init<const nb::dict&, const std::string&, std::uintptr_t>(), "bits"_a, "metric"_a, "stream"_a = 0)
    .def("search", &PyFingerprintSearchIndex::search, "queries"_a, "k"_a, "threshold"_a, "prune"_a, "stream"_a = 0)
    .def("searchSelf", &PyFingerprintSearchIndex::searchSelf, "k"_a, "threshold"_a, "prune"_a, "stream"_a = 0)
    .def("size", &PyFingerprintSearchIndex::size)
    .def("numWords", &PyFingerprintSearchIndex::numWords);
}
