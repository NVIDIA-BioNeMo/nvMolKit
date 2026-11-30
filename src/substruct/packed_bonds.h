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

#ifndef NVMOLKIT_PACKED_BONDS_H
#define NVMOLKIT_PACKED_BONDS_H

#include <cstdint>

namespace nvMolKit {

constexpr int     kMaxBondsPerAtom = 8;
constexpr uint8_t kNoNeighbor      = 0xFF;

/**
 * @brief Packed bond adjacency for a target atom.
 *
 * @tparam MaxBonds Maximum number of bonds per atom (4, 6, or 8)
 *
 * degree: number of valid bonds (0-MaxBonds)
 * neighborIdx: MaxBonds neighbor atom indices
 * bondInfo: MaxBonds packed bond descriptors
 *   - bits [0-3]: bondType (0-15)
 *   - bit [4]: isInRing
 *   - bits [5-7]: unused
 * padding: ensures 4-byte alignment for coalesced GPU memory access
 */
template <int MaxBonds = kMaxBondsPerAtom> struct alignas(4) TargetAtomBondsT {
  static constexpr int kMaxBonds = MaxBonds;
  uint8_t              degree;
  uint8_t              neighborIdx[MaxBonds];
  uint8_t              bondInfo[MaxBonds];
};

/**
 * @brief Packed bond adjacency for a query atom.
 *
 * @tparam MaxBonds Maximum number of bonds per atom (4, 6, or 8)
 *
 * degree: number of valid bonds (0-MaxBonds)
 * neighborIdx: MaxBonds neighbor query atom indices
 * matchMask: MaxBonds precomputed 32-bit match masks
 *   - bits [0-15]: target bond types that match when target isInRing=0
 *   - bits [16-31]: target bond types that match when target isInRing=1
 *
 * Match check: (matchMask >> (isInRing * 16 + bondType)) & 1
 */
template <int MaxBonds = kMaxBondsPerAtom> struct QueryAtomBondsT {
  static constexpr int kMaxBonds = MaxBonds;
  uint8_t              degree;
  uint8_t              neighborIdx[MaxBonds];
  uint32_t             matchMask[MaxBonds];
};

/// Type alias for max-sized target atom bonds (host-side storage)
using TargetAtomBonds = TargetAtomBondsT<kMaxBondsPerAtom>;

/// Type alias for max-sized query atom bonds (host-side storage)
using QueryAtomBonds = QueryAtomBondsT<kMaxBondsPerAtom>;

/**
 * @brief Pack target bond info into a single byte.
 */
inline uint8_t packTargetBondInfo(uint8_t bondType, bool isInRing) {
  return (bondType & 0x0F) | (isInRing ? 0x10 : 0);
}

}  // namespace nvMolKit

#endif  // NVMOLKIT_PACKED_BONDS_H
