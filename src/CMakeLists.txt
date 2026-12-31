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

add_subdirectory(conformer)
add_subdirectory(data_structures)
add_subdirectory(forcefields)
add_subdirectory(minimizer)
add_subdirectory(mcs)
add_subdirectory(substruct)
add_subdirectory(testutils)
add_subdirectory(utils)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/versions.h.in
               ${CMAKE_CURRENT_BINARY_DIR}/versions.h @ONLY)

add_library(nvmolkit_versions INTERFACE)
target_include_directories(nvmolkit_versions
                           INTERFACE ${CMAKE_CURRENT_BINARY_DIR})

add_library(similarity_kernels similarity_kernels.cu)
target_link_libraries(similarity_kernels PRIVATE cuda_error_check device
                                                 cccl_interface)
target_include_directories(similarity_kernels SYSTEM
                           PRIVATE ${Boost_INCLUDE_DIRS})

add_library(Similarity similarity.cpp)
target_link_libraries(
  Similarity
  PUBLIC CUDA::cudart device_vector
  PRIVATE similarity_kernels
          ${RDKit_LIBS}
          device_vector
          device
          openmp_helpers
          OpenMP::OpenMP_CXX
          cccl_interface)
target_include_directories(Similarity SYSTEM PRIVATE ${Boost_INCLUDE_DIRS})

add_library(morganFingerprintKernels morgan_fingerprint_kernels.cu)
target_link_libraries(
  morganFingerprintKernels
  PRIVATE cuda_error_check flatBitVect ${RDKit_LIBS} cccl_interface
  PUBLIC device_vector flatBitVect cuda_error_check)
target_include_directories(morganFingerprintKernels SYSTEM
                           PRIVATE ${Boost_INCLUDE_DIRS})

add_library(
  morganFingerprint morgan_fingerprint.cpp morgan_fingerprint_gpu.cpp
                    morgan_fingerprint_cpu.cpp morgan_fingerprint_common.cpp)
target_link_libraries(
  morganFingerprint
  PRIVATE ${RDKit_LIBS} OpenMP::OpenMP_CXX device openmp_helpers
          pinned_host_allocator
  PUBLIC morganFingerprintKernels)

add_library(symmetricEigenSolver symmetric_eigensolver.cu)
target_link_libraries(symmetricEigenSolver PRIVATE CUDA::cudart
                                                   cuda_error_check device)

add_library(descriptors3d descriptors3d.cu)
target_link_libraries(
  descriptors3d
  PUBLIC conformer_types device_vector
  PRIVATE CUDA::cudart cuda_error_check)

add_library(descriptors3d_mol descriptors3d_mol.cpp)
target_link_libraries(
  descriptors3d_mol
  PUBLIC descriptors3d
  PRIVATE conformer_coord_upload openmp_helpers ${RDKit_LIBS}
          OpenMP::OpenMP_CXX)

add_library(triangle_smooth triangle_smooth.cu)
target_link_libraries(triangle_smooth PRIVATE ${RDKit_LIBS} device_vector)
nvmolkit_skip_rdkit_zmatrix_in_cuda(triangle_smooth)

add_library(embedder_utils embedder_utils.cpp)
target_link_libraries(embedder_utils PRIVATE ${RDKit_LIBS} device_vector
                                             triangle_smooth nvmolkit_versions)

add_library(etkdg_impl etkdg_impl.cpp etkdg_kernels.cu)
target_link_libraries(
  etkdg_impl
  PRIVATE embedder_utils rdkit_dist_geom_flattened OpenMP::OpenMP_CXX
  PUBLIC dist_geom ${RDKit_LIBS} device_vector)
nvmolkit_skip_rdkit_zmatrix_in_cuda(etkdg_impl)

add_library(
  etkdg_stages
  etkdg_stage_coordgen.cu etkdg_stage_distgeom_minimize.cu
  etkdg_stage_update_conformers.cu etkdg_stage_stereochem_checks.cu
  etkdg_stage_etk_minimization.cu etkdg_stage_aio_minimization.cu)
target_link_libraries(
  etkdg_stages
  PUBLIC bfgs
  PRIVATE device
          device_vector
          ${RDKit_LIBS}
          dg_batched_forcefield
          aio_etkdg_batched_forcefield
          etk_batched_forcefield
          ff_kernel_utils
          dist_geom
          rdkit_dist_geom_flattened
          nvmolkit_versions
          etkdg_impl)
nvmolkit_skip_rdkit_zmatrix_in_cuda(etkdg_stages)

add_library(etkdg etkdg.cpp conformer/device_conformer_pruning.cpp)
target_link_libraries(
  etkdg
  PUBLIC bfgs conformer_types
  PRIVATE ${RDKit_LIBS}
          conformer_pruning
          conformer_rmsd
          device
          device_coord_collector
          device_vector
          dist_geom
          embedder_utils
          etkdg_device_collect
          rdkit_dist_geom_flattened
          etkdg_impl
          etkdg_stages
          nvmolkit_versions
          openmp_helpers
          OpenMP::OpenMP_CXX)

add_library(butina butina.cu fused_butina.cu)
target_link_libraries(
  butina
  PUBLIC device_vector
  PRIVATE cuda_error_check cub_helpers nvtx)

add_library(bitbirch bitbirch.cu)
target_link_libraries(
  bitbirch
  PUBLIC device_vector
  PRIVATE cuda_error_check cub_helpers host_vector nvtx)

add_library(aap aap.cu)
target_link_libraries(
  aap
  PUBLIC device_vector diversity_pickers
  PRIVATE ${RDKit_LIBS} cuda_error_check pinned_host_allocator)

add_library(diversity_pickers diversity_pickers.cu)
target_link_libraries(
  diversity_pickers
  PUBLIC device_vector
  PRIVATE cuda_error_check)
target_include_directories(diversity_pickers SYSTEM
                           PRIVATE ${Boost_INCLUDE_DIRS})

add_library(fingerprint_search fingerprint_search.cu)
target_link_libraries(
  fingerprint_search
  PUBLIC device_vector
  PRIVATE cuda_error_check cub_helpers nvtx)

add_library(kmeans kmeans.cu kmeans_mma.cu)
target_link_libraries(
  kmeans
  PUBLIC device_vector
  PRIVATE cuda_error_check diversity_pickers nvtx cccl_interface)
target_include_directories(kmeans SYSTEM PRIVATE ${Boost_INCLUDE_DIRS})

add_library(conformer_rmsd conformer_rmsd.cu)
target_link_libraries(
  conformer_rmsd
  PUBLIC device_vector
  PRIVATE cuda_error_check)

add_library(conformer_rmsd_mol conformer_rmsd_mol.cpp)
target_link_libraries(
  conformer_rmsd_mol
  PUBLIC device_vector conformer_rmsd
  PRIVATE conformer_coord_upload ${RDKit_LIBS})

add_subdirectory(tfd)
