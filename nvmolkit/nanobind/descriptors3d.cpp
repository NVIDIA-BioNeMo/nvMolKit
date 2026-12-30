// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <GraphMol/ROMol.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "nvmolkit/nanobind/array_helpers.h"
#include "nvmolkit/nanobind/python_utils.h"
#include "src/descriptors3d_mol.h"
#include "src/precision/precision_mode.h"
#include "src/utils/device.h"

namespace {

namespace nb = nanobind;
using nvMolKit::nanobind_bindings::castArgument;
using namespace nb::literals;
using nvMolKit::nanobind_bindings::makePyArray;

template <typename T> const T* devicePointer(const nb::dict& interface) {
  const nb::tuple      data    = nb::cast<nb::tuple>(interface["data"]);
  const std::uintptr_t address = nb::cast<std::uintptr_t>(data[0]);
  return reinterpret_cast<const T*>(address);
}

int firstDimension(const nb::dict& interface) {
  const nb::tuple shape = nb::cast<nb::tuple>(interface["shape"]);
  if (nb::len(shape) == 0) {
    throw std::invalid_argument("CUDA array must have at least one dimension");
  }
  return nb::cast<int>(shape[0]);
}

//! Unpack a (positions, atomStarts, molIndices, nMols) tuple of CUDA array interfaces.
nvMolKit::DeviceCoordView deviceCoordViewFromPython(const nb::tuple& coordinates) {
  const nb::dict positions  = nb::cast<nb::dict>(coordinates[0]);
  const nb::dict atomStarts = nb::cast<nb::dict>(coordinates[1]);
  const nb::dict molIndices = nb::cast<nb::dict>(coordinates[2]);

  nvMolKit::DeviceCoordView view;
  view.positions     = devicePointer<double>(positions);
  view.atomStarts    = devicePointer<int32_t>(atomStarts);
  view.molIndices    = devicePointer<int32_t>(molIndices);
  view.numConformers = firstDimension(molIndices);
  view.nMols         = nb::cast<int>(coordinates[3]);
  view.numAtoms      = firstDimension(positions);
  if (firstDimension(atomStarts) != view.numConformers + 1) {
    throw std::invalid_argument("atom_starts must contain one more entry than mol_indices");
  }
  return view;
}

//! Returns (properties dict in request order, molIndices, confIndices and atomStarts, each None when
//! coordinates came from the caller).
template <typename Real>
nb::tuple calc3DPropertiesAs(const std::vector<const RDKit::ROMol*>&  mols,
                             const std::vector<nvMolKit::Property3D>& properties,
                             const nvMolKit::Property3DOptions&       options,
                             cudaStream_t                             stream,
                             const nvMolKit::DeviceCoordView*         view,
                             const int                                preprocessingThreads) {
  auto result = [&] {
    const nb::gil_scoped_release release;
    return nvMolKit::calc3DProperties<Real>(mols, properties, options, stream, view, preprocessingThreads);
  }();

  nb::dict output;
  for (const nvMolKit::Property3D property : properties) {
    auto&           values = result.properties.at(property);
    // Rows are conformers or atoms (property3DExtent); either way the buffer holds rows x width values.
    const int       width  = nvMolKit::property3DWidth(property);
    const nb::tuple shape =
      width == 1 ? nb::make_tuple(values.size()) : nb::make_tuple(values.size() / static_cast<size_t>(width), width);
    output[nb::str(std::string(nvMolKit::property3DName(property)).c_str())] = nb::cast(makePyArray(values, shape));
  }
  // Row labels exist only when coordinates came from the molecules; otherwise the caller already
  // holds the labels of its own coordinate batch.
  if (view != nullptr) {
    return nb::make_tuple(output, nb::none(), nb::none(), nb::none());
  }
  return nb::make_tuple(output,
                        nb::cast(makePyArray(result.molIndices)),
                        nb::cast(makePyArray(result.confIndices)),
                        nb::cast(makePyArray(result.atomStarts)));
}

nb::tuple calc3DProperties(const nb::list&                mols,
                           const nb::list&                propertyNames,
                           const bool                     useAtomicMasses,
                           const double                   whimThreshold,
                           const unsigned int             getawayPrecision,
                           const double                   dclvProbeRadius,
                           const bool                     dclvIncludeSandP,
                           const bool                     dclvIncludeHs,
                           const nb::object&              coordinates,
                           const nvMolKit::PrecisionMode& precision,
                           const int                      preprocessingThreads,
                           const std::uintptr_t           streamPtr) {
  const auto stream = nvMolKit::acquireExternalStream(streamPtr);
  if (!stream) {
    throw std::invalid_argument("Invalid CUDA stream");
  }
  nvMolKit::Property3DOptions options;
  options.moments.useAtomicMasses = useAtomicMasses;
  options.whim.threshold          = whimThreshold;
  options.getaway.precision       = getawayPrecision;
  options.dclv.probeRadius        = dclvProbeRadius;
  options.dclv.includeSandP       = dclvIncludeSandP;
  options.dclv.includeHs          = dclvIncludeHs;

  std::vector<nvMolKit::Property3D> properties;
  for (const nb::handle name : propertyNames) {
    properties.push_back(nvMolKit::property3DFromName(castArgument<std::string>(name)));
  }

  // Keeps every molecule alive while the GIL is released, even if the caller's list changes.
  const nb::tuple                  heldMols = nvMolKit::nanobind_bindings::holdSequence(mols);
  std::vector<const RDKit::ROMol*> molPtrs(nb::len(heldMols));
  for (size_t i = 0; i < molPtrs.size(); ++i) {
    molPtrs[i] = castArgument<const RDKit::ROMol*>(heldMols[i]);
  }

  std::optional<nvMolKit::DeviceCoordView> view;
  if (!coordinates.is_none()) {
    view = deviceCoordViewFromPython(nb::cast<nb::tuple>(coordinates));
  }
  const nvMolKit::DeviceCoordView* viewPtr = view ? &*view : nullptr;
  if (nvMolKit::usesSinglePrecision(precision)) {
    return calc3DPropertiesAs<float>(molPtrs, properties, options, *stream, viewPtr, preprocessingThreads);
  }
  return calc3DPropertiesAs<double>(molPtrs, properties, options, *stream, viewPtr, preprocessingThreads);
}

}  // namespace

NB_MODULE(_descriptors3d, module) {
  nvMolKit::nanobind_bindings::requireRdkitTypes();
  nb::module_::import_("nvmolkit._arrayHelpers");
  nb::module_::import_("nvmolkit._types");
  module.def("Calc3DProperties",
             &calc3DProperties,
             "mols"_a,
             "properties"_a,
             "useAtomicMasses"_a,
             "whimThreshold"_a,
             "getawayPrecision"_a,
             "dclvProbeRadius"_a,
             "dclvIncludeSandP"_a,
             "dclvIncludeHs"_a,
             "coordinates"_a.none(),
             "precision"_a,
             "preprocessingThreads"_a,
             "stream"_a);
}
