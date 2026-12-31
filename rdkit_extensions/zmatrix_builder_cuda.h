// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef NVMOLKIT_ZMATRIX_BUILDER_CUDA_H
#define NVMOLKIT_ZMATRIX_BUILDER_CUDA_H

// Force-included ahead of RDKit's headers in the CUDA sources of the embedding libraries.
//
// RDKit >= 2026.09 includes ZMatrixBuilder.h from Embedder.h and TorsionPreferences.h. It pulls in
// boost::unordered_flat_map, which includes arm_neon.h on aarch64, and nvcc cannot parse that header. Boost can be told
// not to use NEON, but its maps would then have a different layout from the ones RDKit was built with.
//
// CUDA sources only need InternalCoordinates by name, so declare it and skip the header. Code that needs the complete
// type, such as destroying a CrystalFFDetails, fails to compile here and belongs in a .cpp file.
#if __has_include(<GraphMol/DistGeomHelpers/ZMatrixBuilder.h>)
#define RD_Z_MATRIX_BUILDER_H

namespace RDKit::DGeomHelpers {
struct InternalCoordinates;
}  // namespace RDKit::DGeomHelpers
#endif

#endif  // NVMOLKIT_ZMATRIX_BUILDER_CUDA_H
