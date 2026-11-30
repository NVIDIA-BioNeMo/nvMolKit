// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NVMOLKIT_MMFF_MINIMIZE_H
#define NVMOLKIT_MMFF_MINIMIZE_H

#include <optional>
#include <vector>

#include "src/conformer/device_coord_result.h"
#include "src/forcefields/forcefield_constraints.h"
#include "src/forcefields/mmff_properties.h"
#include "src/hardware_options.h"
#include "src/minimizer/bfgs_minimize.h"
#include "src/minimizer/fire_minimizer.h"
#include "src/precision/precision_mode.h"

namespace RDKit {
class ROMol;
}

namespace nvMolKit::MMFF {

//! \brief Optimize conformers for multiple molecules using MMFF force field
//! \param mols The molecules to optimize
//! \param maxIters The maximum number of iterations to perform. Negative means no limit, as in RDKit.
//! \param nonBondedThreshold The radius threshold for non-bonded interactions
//! \param perfOptions Performance tuning options (threading, batching)
//! \param backend The BFGS backend to use (BATCHED, PER_MOLECULE, or HYBRID which auto-selects)
//! \return A vector of vectors of energies, where each inner vector contains energies for conformers of one molecule
std::vector<std::vector<double>> MMFFOptimizeMoleculesConfsBfgs(std::vector<RDKit::ROMol*>& mols,
                                                                int                         maxIters    = 200,
                                                                const MMFFProperties&       properties  = {},
                                                                const BatchHardwareOptions& perfOptions = {},
                                                                BfgsBackend   backend   = BfgsBackend::HYBRID,
                                                                PrecisionMode precision = PrecisionMode::FULL);

std::vector<std::vector<double>> MMFFOptimizeMoleculesConfsBfgs(std::vector<RDKit::ROMol*>&        mols,
                                                                int                                maxIters,
                                                                const std::vector<MMFFProperties>& properties,
                                                                const BatchHardwareOptions&        perfOptions = {},
                                                                BfgsBackend   backend   = BfgsBackend::HYBRID,
                                                                PrecisionMode precision = PrecisionMode::FULL);

//! \brief Result from constraint-aware MMFF minimization.
//!
//! In CoordinateOutput::RDKIT_CONFORMERS mode, @ref energies and @ref converged are populated and
//! @ref device is empty; coordinates are written back into each input molecule's RDKit conformer
//! list. In CoordinateOutput::DEVICE mode, @ref device holds the on-GPU coordinates / energies /
//! convergence flags collected onto the chosen target GPU and the host-side vectors are empty.
struct MMFFMinimizeResult {
  std::vector<std::vector<double>> energies;   //!< Per-molecule, per-conformer final energies (RDKIT mode only).
  std::vector<std::vector<int8_t>> converged;  //!< Per-molecule, per-conformer convergence flags (RDKIT mode only).
  std::optional<DeviceCoordResult> device;     //!< Populated when output==DEVICE.
};

//! \brief Optimize with per-molecule constraints and return convergence status.
//! \param mols The molecules to optimize (positions written back in-place in RDKIT_CONFORMERS mode).
//!             When @p deviceInput is provided, each mol still needs at least one RDKit
//!             conformer; that conformer is only consulted for force-field construction (e.g.
//!             special-case hybridization checks) - the actual starting coordinates come from
//!             @p deviceInput.
//! \param maxIters Maximum BFGS iterations. Negative means no limit, as in RDKit.
//! \param gradTol Gradient convergence tolerance.
//! \param properties Per-molecule MMFF settings.
//! \param constraints Per-molecule constraint specifications. Constraints read anchor positions
//!                    from each mol's RDKit conformer at force-field construction time, so they
//!                    are incompatible with @p deviceInput (whose positions never reach the host
//!                    before contribs are built). To apply constraints, use the RDKit Mol +
//!                    Conformer path (omit @p deviceInput) so anchor positions match the optimizer's
//!                    starting coordinates.
//! \param perfOptions Hardware and batching configuration.
//! \param backend BFGS backend selection.
//! \param output Whether to write coordinates back into RDKit conformers (default) or return them
//!               on-device as a DeviceCoordResult.
//! \param targetGpu In DEVICE mode, the GPU to consolidate the result onto. -1 selects the first
//!                  configured execution GPU (or device 0).
//! \param deviceInput Optional on-device starting coordinates. When supplied, the conformer count
//!                    and (molIdx, confIdx) labels must exactly match the host-side flattening of
//!                    @p mols (one entry per RDKit conformer, in input-mol order, then conformer
//!                    order). Positions are broadcast from @p deviceInput onto each executing GPU.
//! \return Either host-side energies/convergence (RDKIT mode) or a populated `device` field (DEVICE mode).
MMFFMinimizeResult MMFFMinimizeMoleculesConfs(
  std::vector<RDKit::ROMol*>&                                  mols,
  int                                                          maxIters    = 200,
  double                                                       gradTol     = 1e-4,
  const std::vector<MMFFProperties>&                           properties  = {},
  const std::vector<ForceFieldConstraints::PerMolConstraints>& constraints = {},
  const BatchHardwareOptions&                                  perfOptions = {},
  BfgsBackend                                                  backend     = BfgsBackend::HYBRID,
  CoordinateOutput                                             output      = CoordinateOutput::RDKIT_CONFORMERS,
  int                                                          targetGpu   = -1,
  const DeviceCoordResult*                                     deviceInput = nullptr,
  PrecisionMode                                                precision   = PrecisionMode::FULL);

//! \brief Minimize MMFF energies with FIRE 2.0 and report per-conformer convergence.
//! \param mols Molecules whose conformers provide the initial coordinates. In
//!             RDKIT_CONFORMERS mode, optimized coordinates are written back in place.
//! \param maxIters Maximum FIRE iterations. Negative means no limit, as in RDKit.
//! \param fireOptions FIRE integration and convergence settings. A conformer converges when
//!                    its gradient norm satisfies @ref FireOptions::gradTol. The batched backend
//!                    can additionally use energy-plateau detection when enabled.
//! \param properties Per-molecule MMFF settings (one entry per molecule).
//! \param constraints Per-molecule constraint specifications (empty = no constraints).
//! \param perfOptions Hardware and batching configuration.
//! \param backend Execution backend. HYBRID selects a backend from the molecule sizes.
//! \param output Whether to write coordinates back into RDKit conformers (default) or return them
//!               on-device as a DeviceCoordResult.
//! \param targetGpu In DEVICE mode, the GPU to consolidate the result onto. -1 selects the first
//!                  configured execution GPU (or device 0).
//! \return Final energies and convergence flags in RDKIT_CONFORMERS mode, or a device-resident
//!         result in DEVICE mode. A convergence flag is false when @p maxIters is reached first.
MMFFMinimizeResult MMFFMinimizeMoleculesConfsFire(
  std::vector<RDKit::ROMol*>&                                  mols,
  int                                                          maxIters    = 200,
  const FireOptions&                                           fireOptions = {},
  const std::vector<MMFFProperties>&                           properties  = {},
  const std::vector<ForceFieldConstraints::PerMolConstraints>& constraints = {},
  const BatchHardwareOptions&                                  perfOptions = {},
  FireBackend                                                  backend     = FireBackend::HYBRID,
  CoordinateOutput                                             output      = CoordinateOutput::RDKIT_CONFORMERS,
  int                                                          targetGpu   = -1,
  PrecisionMode                                                precision   = PrecisionMode::FULL);

//! \brief Minimize MMFF energies with FIRE 2.0 and return the final energy of each conformer.
//! \note Use @ref MMFFMinimizeMoleculesConfsFire when convergence status is required.
std::vector<std::vector<double>> MMFFOptimizeMoleculesConfsFire(std::vector<RDKit::ROMol*>&        mols,
                                                                int                                maxIters    = 200,
                                                                const FireOptions&                 fireOptions = {},
                                                                const std::vector<MMFFProperties>& properties  = {},
                                                                const BatchHardwareOptions&        perfOptions = {},
                                                                FireBackend   backend   = FireBackend::HYBRID,
                                                                PrecisionMode precision = PrecisionMode::FULL);

}  // namespace nvMolKit::MMFF
#endif  // NVMOLKIT_MMFF_MINIMIZE_H
