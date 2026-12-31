// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef NVMOLKIT_NANOBIND_PYTHON_UTILS_H
#define NVMOLKIT_NANOBIND_PYTHON_UTILS_H

#include <GraphMol/ROMol.h>
#include <nanobind/nanobind.h>

#include <string>

namespace nvMolKit::nanobind_bindings {

namespace nb = nanobind;

//! Raises ImportError unless this module can see RDKit's Python types. nanobind shares bound types between
//! extensions only when they were built with the same nanobind ABI tag. With a different nanobind version, the build
//! and import succeed, but every call taking an RDKit object fails with an unhelpful TypeError.
inline void requireRdkitTypes() {
  nb::module_::import_("rdkit.Chem");
  if (!nb::type<RDKit::ROMol>().is_valid()) {
    const std::string message =
      std::string("nvMolKit cannot use RDKit's Python types: nvMolKit was built with nanobind ABI '") +
      nb::detail::abi_tag() +
      "', which RDKit's nanobind bindings do not share. Rebuild nvMolKit with the nanobind version RDKit was built "
      "with, for example with pip install --no-build-isolation in RDKit's environment.";
    throw nb::import_error(message.c_str());
  }
}

//! nb::cast for caller-supplied values. A bare nb::cast failure reaches Python as RuntimeError("std::bad_cast").
template <typename T> T castArgument(const nb::handle value) {
  try {
    return nb::cast<T>(value);
  } catch (const nb::cast_error&) {
    const std::string message = std::string("Unsupported argument type: ") + nb::type_name(value.type()).c_str();
    throw nb::type_error(message.c_str());
  }
}

//! Copies a Python sequence into a tuple. The tuple keeps every element alive while the GIL is released, even if
//! another Python thread modifies the caller's list meanwhile.
inline nb::tuple holdSequence(const nb::handle sequence) {
  PyObject* const tuple = PySequence_Tuple(sequence.ptr());
  if (tuple == nullptr) {
    throw nb::python_error();
  }
  return nb::steal<nb::tuple>(tuple);
}

}  // namespace nvMolKit::nanobind_bindings

#endif  // NVMOLKIT_NANOBIND_PYTHON_UTILS_H
