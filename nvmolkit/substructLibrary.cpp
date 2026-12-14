// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <GraphMol/ROMol.h>

#include <boost/noncopyable.hpp>
#include <boost/python.hpp>
#include <boost/python/stl_iterator.hpp>
#include <cstddef>
#include <vector>

#include "nvmolkit/boost_python_utils.h"
#include "src/substruct/substruct_library.h"

namespace {

using namespace boost::python;

using nvMolKit::ScopedGilRelease;

list toPyList(const std::vector<unsigned int>& ids) {
  list result{detail::new_reference(PyList_New(static_cast<Py_ssize_t>(ids.size())))};
  for (std::size_t i = 0; i < ids.size(); ++i) {
    // PyList_SET_ITEM steals the reference released from the handle.
    PyList_SET_ITEM(result.ptr(), static_cast<Py_ssize_t>(i), handle<>(PyLong_FromUnsignedLong(ids[i])).release());
  }
  return result;
}

unsigned int addMolecule(nvMolKit::SubstructLibrary& library, const RDKit::ROMol& molecule) {
  const ScopedGilRelease release;
  return library.addMol(molecule);
}

list addMolecules(nvMolKit::SubstructLibrary& library, const object& molecules) {
  std::vector<object>              owners;
  std::vector<const RDKit::ROMol*> pointers;
  stl_input_iterator<object>       iterator(molecules), end;
  for (; iterator != end; ++iterator) {
    owners.push_back(*iterator);
    pointers.push_back(extract<const RDKit::ROMol*>(owners.back()));
  }

  std::vector<unsigned int> ids;
  {
    const ScopedGilRelease release;
    ids = library.addMols(pointers);
  }
  return toPyList(ids);
}

void finalize(nvMolKit::SubstructLibrary& library) {
  const ScopedGilRelease release;
  library.finalize();
}

list getMatches(nvMolKit::SubstructLibrary& library, const RDKit::ROMol& query, int maxResults) {
  std::vector<unsigned int> ids;
  {
    const ScopedGilRelease release;
    ids = library.getMatches(query, maxResults);
  }
  return toPyList(ids);
}

std::size_t countMatches(nvMolKit::SubstructLibrary& library, const RDKit::ROMol& query) {
  const ScopedGilRelease release;
  return library.countMatches(query);
}

bool hasMatch(nvMolKit::SubstructLibrary& library, const RDKit::ROMol& query) {
  const ScopedGilRelease release;
  return library.hasMatch(query);
}

// Accessors wait on the library's lock, so they release the GIL like the operations do.
template <std::size_t (nvMolKit::SubstructLibrary::*Accessor)() const>
std::size_t withoutGil(const nvMolKit::SubstructLibrary& library) {
  const ScopedGilRelease release;
  return (library.*Accessor)();
}

}  // namespace

BOOST_PYTHON_MODULE(_substructLibrary) {
  import("rdkit.Chem.rdchem");
  import("nvmolkit._substructure");

  class_<nvMolKit::SubstructLibrary, boost::noncopyable>(
    "SubstructLibrary",
    init<nvMolKit::SubstructSearchConfig, bool>(
      (arg("config") = nvMolKit::SubstructSearchConfig(), arg("usePatternFingerprints") = true)))
    .def("addMol", &addMolecule)
    .def("addMols", &addMolecules)
    .def("finalize", &finalize)
    .def("getMatches", &getMatches, (arg("query"), arg("maxResults") = -1))
    .def("countMatches", &countMatches)
    .def("hasMatch", &hasMatch)
    .def("__len__", &withoutGil<&nvMolKit::SubstructLibrary::size>)
    .add_property("pendingSize", &withoutGil<&nvMolKit::SubstructLibrary::pendingSize>)
    .add_property("maxConcurrentQueries", &withoutGil<&nvMolKit::SubstructLibrary::maxConcurrentQueries>);
}
