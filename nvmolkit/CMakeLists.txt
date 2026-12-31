# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

set(CMAKE_SHARED_MODULE_PREFIX "")

if(NVMOLKIT_PYTHON_BINDING_BACKEND STREQUAL "NANOBIND")
  add_subdirectory(nanobind)
  return()
endif()

add_library(_DataStructs MODULE DataStructs.cpp)
target_link_libraries(
  _DataStructs PUBLIC ${Boost_LIBRARIES} ${PYTHON_LIBRARIES} ${RDKit_LIBS}
                      Similarity fingerprint_search device)
target_include_directories(_DataStructs PRIVATE ${Python_INCLUDE_DIRS})
installpythontarget(_DataStructs ./)

add_library(_Fingerprints MODULE fingerprints.cpp)
target_link_libraries(
  _Fingerprints
  ${Boost_LIBRARIES}
  ${PYTHON_LIBRARIES}
  ${RDKit_LIBS}
  morganFingerprint
  device
  nvtx
  CUDA::cudart)
target_include_directories(_Fingerprints PRIVATE ${Python_INCLUDE_DIRS})
installpythontarget(_Fingerprints ./)

add_library(_arrayHelpers MODULE array_helpers.cpp)
target_link_libraries(_arrayHelpers PUBLIC ${Boost_LIBRARIES} device_vector)
target_include_directories(_arrayHelpers PUBLIC ${Python_INCLUDE_DIRS})
target_include_directories(_arrayHelpers SYSTEM PUBLIC ${Boost_INCLUDE_DIRS})
installpythontarget(_arrayHelpers ./)

add_library(_types MODULE types.cpp)
target_link_libraries(_types PUBLIC ${Boost_LIBRARIES} ${PYTHON_LIBRARIES})
target_include_directories(_types PUBLIC ${PROJECT_SOURCE_DIR}/src
                                         ${Python_INCLUDE_DIRS})
target_include_directories(_types SYSTEM PUBLIC ${Boost_INCLUDE_DIRS})
installpythontarget(_types ./)

add_library(_mmffOptimization MODULE mmffOptimization.cpp)
target_link_libraries(_mmffOptimization PUBLIC ${Boost_LIBRARIES}
                                               ${PYTHON_LIBRARIES})
target_link_libraries(_mmffOptimization PRIVATE ${RDKit_LIBS} mmff_minimize
                                                ff_utils)
target_include_directories(_mmffOptimization PUBLIC ${Python_INCLUDE_DIRS})
target_include_directories(_mmffOptimization SYSTEM
                           PUBLIC ${Boost_INCLUDE_DIRS})
installpythontarget(_mmffOptimization ./)

add_library(_uffOptimization MODULE uffOptimization.cpp)
target_link_libraries(_uffOptimization PUBLIC ${Boost_LIBRARIES}
                                              ${PYTHON_LIBRARIES})
target_link_libraries(_uffOptimization PRIVATE ${RDKit_LIBS} uff_minimize
                                               ff_utils)
target_include_directories(_uffOptimization PUBLIC ${Python_INCLUDE_DIRS})
target_include_directories(_uffOptimization SYSTEM PUBLIC ${Boost_INCLUDE_DIRS})
installpythontarget(_uffOptimization ./)

add_library(_batchedForcefield MODULE batchedForcefield.cpp)
target_link_libraries(_batchedForcefield PUBLIC ${Boost_LIBRARIES}
                                                ${PYTHON_LIBRARIES})
target_link_libraries(
  _batchedForcefield
  PRIVATE ${RDKit_LIBS}
          mmff_minimize
          uff_minimize
          mmff_batched_forcefield
          uff_batched_forcefield
          batched_forcefield
          rdkit_mmff_flattened
          rdkit_uff_flattened
          device
          device_vector
          ff_utils)
target_include_directories(_batchedForcefield PUBLIC ${Python_INCLUDE_DIRS})
target_include_directories(_batchedForcefield SYSTEM
                           PUBLIC ${Boost_INCLUDE_DIRS})
installpythontarget(_batchedForcefield ./)

add_library(_embedMolecules MODULE embedMolecules.cpp)
target_link_libraries(_embedMolecules PUBLIC ${Boost_LIBRARIES}
                                             ${PYTHON_LIBRARIES} device_vector)
target_link_libraries(_embedMolecules PRIVATE ${RDKit_LIBS} dist_geom etkdg)
target_include_directories(_embedMolecules PUBLIC ${Python_INCLUDE_DIRS})
target_include_directories(_embedMolecules SYSTEM PUBLIC ${Boost_INCLUDE_DIRS})
installpythontarget(_embedMolecules ./)

add_library(_clustering MODULE clustering.cpp)
target_link_libraries(
  _clustering
  PUBLIC ${Boost_LIBRARIES}
         ${PYTHON_LIBRARIES}
         device_vector
         bitbirch
         butina
         aap
         diversity_pickers
         kmeans
         device)
target_link_libraries(_clustering PRIVATE ${RDKit_LIBS})
target_include_directories(_clustering PUBLIC ${Boost_INCLUDE_DIRS}
                                              ${Python_INCLUDE_DIRS})
installpythontarget(_clustering ./)

add_library(_conformerRmsd MODULE conformerRmsd.cpp)
target_link_libraries(
  _conformerRmsd PUBLIC ${Boost_LIBRARIES} ${PYTHON_LIBRARIES} device_vector
                        conformer_rmsd_mol device)
target_link_libraries(_conformerRmsd PRIVATE ${RDKit_LIBS})
target_include_directories(_conformerRmsd PUBLIC ${Boost_INCLUDE_DIRS}
                                                 ${Python_INCLUDE_DIRS})
installpythontarget(_conformerRmsd ./)

add_library(_descriptors3d MODULE descriptors3d.cpp)
target_link_libraries(
  _descriptors3d PUBLIC ${Boost_LIBRARIES} ${PYTHON_LIBRARIES}
                        descriptors3d_mol device CUDA::cudart)
target_link_libraries(_descriptors3d PRIVATE ${RDKit_LIBS})
target_include_directories(_descriptors3d PUBLIC ${Boost_INCLUDE_DIRS}
                                                 ${Python_INCLUDE_DIRS})
installpythontarget(_descriptors3d ./)

add_library(_substructure MODULE substructure.cpp)
target_link_libraries(_substructure PUBLIC ${Boost_LIBRARIES}
                                           ${PYTHON_LIBRARIES})
target_link_libraries(_substructure PRIVATE ${RDKit_LIBS} substructure_search
                                            pinned_host_allocator)
target_include_directories(_substructure PUBLIC ${Boost_INCLUDE_DIRS}
                                                ${Python_INCLUDE_DIRS})
installpythontarget(_substructure ./)

add_library(_substructLibrary MODULE substructLibrary.cpp)
target_link_libraries(_substructLibrary PUBLIC ${Boost_LIBRARIES}
                                               ${PYTHON_LIBRARIES})
target_link_libraries(_substructLibrary PRIVATE ${RDKit_LIBS} substruct_library)
target_include_directories(_substructLibrary PUBLIC ${Boost_INCLUDE_DIRS}
                                                    ${Python_INCLUDE_DIRS})
installpythontarget(_substructLibrary ./)

add_library(_mcs MODULE mcs.cpp)
target_link_libraries(_mcs PUBLIC ${Boost_LIBRARIES} ${PYTHON_LIBRARIES})
target_link_libraries(_mcs PRIVATE ${RDKit_LIBS} mcs_search CUDA::cudart)
target_include_directories(_mcs PUBLIC ${Boost_INCLUDE_DIRS}
                                       ${Python_INCLUDE_DIRS})
installpythontarget(_mcs ./)

add_library(_TFD MODULE tfd.cpp)
target_link_libraries(_TFD PUBLIC ${Boost_LIBRARIES} ${PYTHON_LIBRARIES}
                                  device_vector)
target_link_libraries(_TFD PRIVATE ${RDKit_LIBS} tfd_gpu CUDA::cudart)
target_include_directories(_TFD PUBLIC ${Boost_INCLUDE_DIRS}
                                       ${Python_INCLUDE_DIRS})
installpythontarget(_TFD ./)

installpythonsharedlibraries(${PROJECT_SOURCE_DIR} ./)
