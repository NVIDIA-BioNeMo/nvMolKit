# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Types facilitating GPU-accelerated operations."""

from collections.abc import Iterable
from enum import Enum
from typing import Any, NamedTuple

import numpy as np
import torch

# These imports populate Boost.Python's global converter registry. Keep this
# bootstrap sequence developer-controlled so future binding dependencies are
# not silently reordered by the formatter.
# PrecisionMode must be registered before extensions that expose it as a
# default argument.
# isort: off
from nvmolkit import _types
from nvmolkit import _arrayHelpers  # noqa: F401
from nvmolkit import _embedMolecules  # type: ignore
# isort: on


class FireOptions:
    """Configures the FIRE minimizer.

    The native defaults are tuned for nvMolKit GPU workloads. Kernel units are
    kcal/mol for energy, Angstrom for position, amu for mass, and ps for time.
    """

    def __init__(self) -> None:
        """Create FIRE options initialized to the native nvMolKit defaults."""
        self._native = _types.FireOptions()

    @property
    def dtInit(self) -> float:
        """Initial time step in picoseconds."""
        return self._native.dtInit

    @dtInit.setter
    def dtInit(self, value: float) -> None:
        self._native.dtInit = float(value)

    @property
    def dtMinFactor(self) -> float:
        """Lower time-step bound as a fraction of :attr:`dtInit`."""
        return self._native.dtMinFactor

    @dtMinFactor.setter
    def dtMinFactor(self, value: float) -> None:
        self._native.dtMinFactor = float(value)

    @property
    def dtMaxFactor(self) -> float:
        """Upper time-step bound as a fraction of :attr:`dtInit`."""
        return self._native.dtMaxFactor

    @dtMaxFactor.setter
    def dtMaxFactor(self, value: float) -> None:
        self._native.dtMaxFactor = float(value)

    @property
    def dMax(self) -> float:
        """Maximum per-step displacement-vector norm in Angstrom."""
        return self._native.dMax

    @dMax.setter
    def dMax(self, value: float) -> None:
        self._native.dMax = float(value)

    @property
    def timeStepIncrement(self) -> float:
        """Time-step multiplier after sustained positive power."""
        return self._native.timeStepIncrement

    @timeStepIncrement.setter
    def timeStepIncrement(self, value: float) -> None:
        self._native.timeStepIncrement = float(value)

    @property
    def timeStepDecrement(self) -> float:
        """Time-step multiplier when power becomes negative."""
        return self._native.timeStepDecrement

    @timeStepDecrement.setter
    def timeStepDecrement(self, value: float) -> None:
        self._native.timeStepDecrement = float(value)

    @property
    def nMinForIncrease(self) -> int:
        """Positive-power steps required before increasing the time step."""
        return self._native.nMinForIncrease

    @nMinForIncrease.setter
    def nMinForIncrease(self, value: int) -> None:
        self._native.nMinForIncrease = int(value)

    @property
    def alphaInit(self) -> float:
        """Initial force-velocity mixing coefficient."""
        return self._native.alphaInit

    @alphaInit.setter
    def alphaInit(self, value: float) -> None:
        self._native.alphaInit = float(value)

    @property
    def alphaDecrement(self) -> float:
        """Mixing-coefficient decay while power remains positive."""
        return self._native.alphaDecrement

    @alphaDecrement.setter
    def alphaDecrement(self, value: float) -> None:
        self._native.alphaDecrement = float(value)

    @property
    def useMass(self) -> bool:
        """Whether force kicks are weighted by per-atom masses."""
        return self._native.useMass

    @useMass.setter
    def useMass(self, value: bool) -> None:
        self._native.useMass = bool(value)

    @property
    def gradTol(self) -> float:
        """Convergence threshold on ``sqrt(sum(grad**2))`` per system."""
        return self._native.gradTol

    @gradTol.setter
    def gradTol(self, value: float) -> None:
        self._native.gradTol = float(value)

    @property
    def takeHalfStepBack(self) -> bool:
        """Whether to take an ASE FIRE2 half-step back after negative power."""
        return self._native.takeHalfStepBack

    @takeHalfStepBack.setter
    def takeHalfStepBack(self, value: bool) -> None:
        self._native.takeHalfStepBack = bool(value)

    @property
    def abcCorrection(self) -> bool:
        """Whether to apply the Accelerated Bias-Correction multiplier."""
        return self._native.abcCorrection

    @abcCorrection.setter
    def abcCorrection(self, value: bool) -> None:
        self._native.abcCorrection = bool(value)

    @property
    def stuckDetectionEnabled(self) -> bool:
        """Whether an energy plateau can declare a system converged."""
        return self._native.stuckDetectionEnabled

    @stuckDetectionEnabled.setter
    def stuckDetectionEnabled(self, value: bool) -> None:
        self._native.stuckDetectionEnabled = bool(value)

    @property
    def stuckEnergyRelTol(self) -> float:
        """Relative energy tolerance used for plateau detection."""
        return self._native.stuckEnergyRelTol

    @stuckEnergyRelTol.setter
    def stuckEnergyRelTol(self, value: float) -> None:
        self._native.stuckEnergyRelTol = float(value)

    @property
    def stuckStreakLength(self) -> int:
        """Consecutive plateau polls required to declare a system stuck."""
        return self._native.stuckStreakLength

    @stuckStreakLength.setter
    def stuckStreakLength(self, value: int) -> None:
        self._native.stuckStreakLength = int(value)

    @property
    def stuckEvalEveryNPolls(self) -> int:
        """Number of convergence polls between plateau-energy samples."""
        return self._native.stuckEvalEveryNPolls

    @stuckEvalEveryNPolls.setter
    def stuckEvalEveryNPolls(self, value: int) -> None:
        self._native.stuckEvalEveryNPolls = int(value)

    def _as_native(self):
        """Internal: return the underlying native FireOptions object."""
        return self._native


class HardwareOptions:
    """Configures GPU hardware settings for batch operations.

    Use this class to control threading and batching behavior for GPU-accelerated
    workflows such as ETKDG embedding and MMFF optimization.

    Parameters:
        preprocessingThreads: Number of CPU threads for preprocessing. Use -1 to auto-detect and use all CPU threads.
        batchSize: Number of conformers processed per batch. -1 for default.
        batchesPerGpu: Number of batches processed concurrently on each GPU. Use -1 for default.
        gpuIds: GPU device IDs to target. Provide an empty list to use all available GPUs.
    """

    def __init__(
        self,
        preprocessingThreads: int = -1,
        batchSize: int = -1,
        batchesPerGpu: int = -1,
        gpuIds: Iterable[int] | None = None,
    ) -> None:
        """Create hardware options backed by the native BatchHardwareOptions type."""
        if _embedMolecules is None:  # propagate real import failure early
            raise ImportError("nvmolkit._embedMolecules is not available; build native extensions")
        native = _embedMolecules.BatchHardwareOptions()
        native.preprocessingThreads = int(preprocessingThreads)
        native.gpuIds = list(gpuIds) if gpuIds is not None else []
        self._native = native
        self.batchSize = batchSize
        self.batchesPerGpu = batchesPerGpu  # reuses setter validation

    @property
    def preprocessingThreads(self) -> int:
        """Number of CPU threads for preprocessing. -1 auto-detects."""
        return self._native.preprocessingThreads

    @preprocessingThreads.setter
    def preprocessingThreads(self, value: int) -> None:
        self._native.preprocessingThreads = int(value)

    @property
    def batchSize(self) -> int:
        """Number of conformers per batch. -1 selects an auto-tuned value."""
        return self._native.batchSize

    @batchSize.setter
    def batchSize(self, value: int) -> None:
        value = int(value)
        if value < -1:
            raise ValueError("batchSize must be non-negative or -1 for default")
        self._native.batchSize = value

    @property
    def batchesPerGpu(self) -> int:
        """Batches processed concurrently on each GPU. -1 auto."""
        return self._native.batchesPerGpu

    @batchesPerGpu.setter
    def batchesPerGpu(self, value: int) -> None:
        value = int(value)
        if value != -1 and value <= 0:
            raise ValueError("batchesPerGpu must be greater than 0 or -1 for automatic")
        self._native.batchesPerGpu = value

    @property
    def gpuIds(self) -> list[int]:
        """GPU device IDs to target. Empty list uses all available GPUs."""
        return list(self._native.gpuIds)

    @gpuIds.setter
    def gpuIds(self, value: Iterable[int]) -> None:
        self._native.gpuIds = list(value)

    def _as_native(self):
        """Internal: return the underlying BatchHardwareOptions object."""
        return self._native

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of this object's fields.

        The returned dictionary can be persisted with :func:`json.dump` and
        round-tripped through :meth:`from_dict`.
        """
        return {
            "preprocessingThreads": self.preprocessingThreads,
            "batchSize": self.batchSize,
            "batchesPerGpu": self.batchesPerGpu,
            "gpuIds": list(self.gpuIds),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareOptions":
        """Create a :class:`HardwareOptions` from a dictionary produced by :meth:`to_dict`.

        Unknown keys are rejected so callers catch typos early. Missing keys
        fall back to the constructor defaults.
        """
        known = {"preprocessingThreads", "batchSize", "batchesPerGpu", "gpuIds"}
        unknown = set(data) - known
        if unknown:
            raise KeyError(f"Unknown HardwareOptions keys: {sorted(unknown)}")
        return cls(**{key: data[key] for key in known if key in data})


PrecisionMode = _types.PrecisionMode
"""Device precision mode: :attr:`FULL` or :attr:`SINGLE`."""


class AsyncGpuResult:
    """Handle to a GPU result.

    Populates the ``__cuda_array_interface__`` attribute which can be consumed by other libraries. Note that
    this result is async, and the data cannot be accessed without a sync, such as ``torch.cuda.synchronize()``.
    """

    def __init__(self, obj, gpu_id: int | None = None):
        """Internal construction of the AsyncGpuResult object.

        Args:
            obj: An object exposing ``__cuda_array_interface__``.
            gpu_id: Optional GPU device id where the underlying buffer lives. If omitted, torch
                infers the device from the CUDA pointer attributes (typically the current device).
        """
        if not hasattr(obj, "__cuda_array_interface__"):
            raise TypeError(f"Object {obj} does not have a __cuda_array_interface__ attribute")
        device = "cuda" if gpu_id is None else f"cuda:{int(gpu_id)}"
        self.arr = torch.as_tensor(obj, device=device)

    @property
    def __cuda_array_interface__(self):
        """Return the CUDA array interface for the underlying data."""
        return self.arr.__cuda_array_interface__

    @property
    def device(self):
        """Return the device of the underlying data."""
        return self.arr.device

    def torch(self):
        """Return the underlying data as a torch tensor. This is an asynchronous operation."""
        return self.arr

    def numpy(self):
        """Return the underlying data as a numpy array. This is a blocking operation."""
        torch.cuda.synchronize()
        return self.arr.cpu().numpy()


ArrayInput = AsyncGpuResult | torch.Tensor | np.ndarray


def _validate_cuda_stream(stream: torch.cuda.Stream | None) -> torch.cuda.Stream | None:
    if stream is not None and not isinstance(stream, torch.cuda.Stream):
        raise TypeError(f"stream must be a torch.cuda.Stream or None, got {type(stream).__name__}")
    return stream


def _cuda_device(value: ArrayInput) -> torch.device | None:
    if isinstance(value, AsyncGpuResult):
        return value.device
    if isinstance(value, torch.Tensor) and value.is_cuda:
        return value.device
    return None


def _resolve_cuda_stream(stream: torch.cuda.Stream | None, *inputs: ArrayInput) -> torch.cuda.Stream:
    _validate_cuda_stream(stream)
    if stream is not None:
        return stream

    for value in inputs:
        device = _cuda_device(value)
        if device is not None:
            return torch.cuda.current_stream(device)
    return torch.cuda.current_stream()


def _as_cuda_tensor(
    name: str,
    value: ArrayInput,
    *,
    stream: torch.cuda.Stream,
) -> torch.Tensor:
    """Return *value* as a CUDA tensor ordered on *stream*.

    ``AsyncGpuResult`` and CUDA tensors are zero-copy. CPU tensors and NumPy
    arrays are copied to the stream device. API-specific dtype, shape, and
    layout checks live in the public wrappers that know their native contracts.
    """
    if isinstance(value, AsyncGpuResult):
        tensor = value.torch()
    elif isinstance(value, torch.Tensor):
        tensor = value
    elif isinstance(value, np.ndarray):
        if not value.flags.c_contiguous:
            value = np.ascontiguousarray(value)
        tensor = torch.as_tensor(value)
    else:
        raise TypeError(
            f"{name} must be an AsyncGpuResult, torch.Tensor, or numpy.ndarray, got {type(value).__name__}"
        )

    target_device = stream.device
    if not tensor.is_cuda:
        return tensor.to(device=target_device, non_blocking=True)
    if tensor.device != target_device:
        raise ValueError(f"{name} is on {tensor.device}, but stream is on {target_device}")
    return tensor


class CoordinateOutput(Enum):
    """Selects how conformer-producing APIs return optimized coordinates.

    - ``RDKIT_CONFORMERS``: Optimized coordinates are written back into each input molecule's
      RDKit conformer list and energies (where applicable) are returned as Python lists.
    - ``DEVICE``: coordinates and (where applicable) energies stay on the GPU and are returned
      as a :class:`Device3DResult`. Use this to chain GPU-accelerated workflows without host
      round-trips.
    """

    RDKIT_CONFORMERS = "rdkit"
    DEVICE = "device"


class Dense3DResult(NamedTuple):
    """Dense padded view of a :class:`Device3DResult`.

    All three tensors share the same ``(n_mols, max_confs, max_atoms[, 3])`` batch shape.

    - ``values``: float64, shape ``(n_mols, max_confs, max_atoms, 3)``. Padded entries hold
      the ``pad_value`` passed to :meth:`Device3DResult.dense` (default NaN).
    - ``conf_mask``: bool, shape ``(n_mols, max_confs)``. ``True`` where a real conformer
      exists; ``False`` for pad slots (molecules with fewer conformers than ``max_confs``).
    - ``atom_mask``: bool, shape ``(n_mols, max_confs, max_atoms)``. ``True`` where a real
      atom-vector exists; ``False`` where the atom or conformer slot is padded.
    """

    values: "torch.Tensor"
    conf_mask: "torch.Tensor"
    atom_mask: "torch.Tensor"


class Device3DResult:
    """On-device, flat CSR-style result of a per-atom 3-vector pipeline.

    Used for conformer coordinates produced by ETKDG and MMFF/UFF minimization. All buffers
    live on a single GPU identified by :attr:`gpu_id`. Sizes are linked as follows:

    - :attr:`values` has shape ``(total_atoms, 3)`` (float64). Holds conformer positions.
    - :attr:`atom_starts` has shape ``(n_conformers + 1,)`` (int32). The slice
      ``values[atom_starts[i]:atom_starts[i+1]]`` holds conformer ``i``'s atoms.
    - :attr:`mol_indices` has shape ``(n_conformers,)`` (int32) and maps each conformer to its
      input molecule index.
    - :attr:`conf_indices` has shape ``(n_conformers,)`` (int32) and gives each conformer's
      per-molecule conformer index.
    - :attr:`energies` (MMFF/UFF minimization only) has shape ``(n_conformers,)`` (float64).
    - :attr:`converged` (MMFF/UFF minimization only) has shape ``(n_conformers,)`` (int8; 1 = converged).
    - :attr:`n_mols` is the number of molecules in the original input batch, including those that
      produced zero conformers. This is the authoritative outer-list length for per-molecule views.

    Buffers are exposed as :class:`AsyncGpuResult` to enable zero-copy interoperability with
    PyTorch / CuPy. Synchronize before consuming on the host (e.g. ``torch.cuda.synchronize()``).
    """

    def __init__(
        self,
        values: AsyncGpuResult,
        atom_starts: AsyncGpuResult,
        mol_indices: AsyncGpuResult,
        conf_indices: AsyncGpuResult,
        gpu_id: int,
        n_mols: int,
        energies: AsyncGpuResult | None = None,
        converged: AsyncGpuResult | None = None,
    ) -> None:
        """Create a device result from GPU-resident CSR-style buffers."""
        self.values = values
        self.atom_starts = atom_starts
        self.mol_indices = mol_indices
        self.conf_indices = conf_indices
        self.energies = energies
        self.converged = converged
        self.gpu_id = int(gpu_id)
        self.n_mols = int(n_mols)

    @property
    def num_conformers(self) -> int:
        """Total number of conformers represented in this result."""
        return int(self.atom_starts.torch().numel()) - 1

    def per_molecule(self) -> list[list["torch.Tensor"]]:
        """Return a nested list of per-molecule, per-conformer atom-vector views.

        The outer list has length :attr:`n_mols` and is indexed by input molecule index.
        Molecules that produced zero conformers have an empty inner list. The inner list
        contains one ``(n_atoms, 3)`` torch view per conformer. Views share storage with
        :attr:`values` (no copy). As in :meth:`dense`, conformers whose molecule index is
        outside ``[0, n_mols)`` or whose conformer index is negative are left out.
        Reading the index tensors via ``.tolist()`` implicitly
        synchronizes; reading values still requires the caller to synchronize.
        """
        values = self.values.torch()
        atom_starts = self.atom_starts.torch().tolist()
        mol_indices = self.mol_indices.torch().tolist()
        conf_indices = self.conf_indices.torch().tolist()
        result: list[list[torch.Tensor]] = [[] for _ in range(self.n_mols)]
        for conf_idx, (mol_idx, conf_label) in enumerate(zip(mol_indices, conf_indices, strict=True)):
            if not 0 <= mol_idx < self.n_mols or conf_label < 0:
                continue
            start = atom_starts[conf_idx]
            stop = atom_starts[conf_idx + 1]
            result[mol_idx].append(values[start:stop])
        return result

    def dense(self, pad_value: float = float("nan")) -> "Dense3DResult":
        """Materialize a padded dense ``(n_mols, max_confs, max_atoms, 3)`` tensor.

        Axes are padded as follows:

        - **conformer axis**: molecules with fewer than ``max_confs`` conformers (including
          complete failures) receive ``pad_value``-filled conformer slices.
        - **atom axis**: conformers with fewer than ``max_atoms`` atoms are padded with
          ``pad_value``.

        Returns a :class:`Dense3DResult` with ``values``, ``conf_mask``
        ``(n_mols, max_confs)`` and ``atom_mask`` ``(n_mols, max_confs, max_atoms)``.
        Both masks are ``True`` where the data is real, ``False`` where padded.
        Reading the index tensors synchronizes implicitly.
        """
        values = self.values.torch()
        index = _atom_row_index(self.atom_starts, self.mol_indices, self.conf_indices, self.n_mols, values.shape[0])
        return Dense3DResult(
            values=_scatter_atom_rows(values, index, _atom_row_gather(index), pad_value),
            conf_mask=index.conf_mask,
            atom_mask=index.atom_mask,
        )


class _AtomRowIndex(NamedTuple):
    """Padded layout of a CSR conformer batch: masks plus each conformer's valid atom-row range."""

    conf_mask: "torch.Tensor"
    atom_mask: "torch.Tensor"
    starts: "torch.Tensor"
    sizes: "torch.Tensor"
    molecules: "torch.Tensor"
    conformers: "torch.Tensor"
    labelled: "torch.Tensor"


class _AtomRowGather(NamedTuple):
    """Dense ``(molecule, conformer, atom)`` position of every per-atom row of the valid conformers."""

    rows: "torch.Tensor"
    molecule: "torch.Tensor"
    conformer: "torch.Tensor"
    atom: "torch.Tensor"


def _atom_row_index(
    atom_starts: AsyncGpuResult,
    mol_indices: AsyncGpuResult,
    conf_indices: AsyncGpuResult,
    n_mols: int,
    n_rows: int | None = None,
) -> _AtomRowIndex:
    """Map each conformer's ``atom_starts`` range to padded ``(n_mols, max_confs, max_atoms)`` slots.

    Conformers whose range is empty, starts below zero or, when ``n_rows`` (the number of per-atom rows) is given,
    ends past it, have no atom slots. Conformers whose molecule index is outside ``[0, n_mols)`` or whose conformer
    index is negative have no slot at all. Two conformers with the same molecule and conformer index raise a
    ``ValueError``. Reading the index tensors synchronizes implicitly.
    """
    starts = atom_starts.torch().to(torch.int64)
    mols = mol_indices.torch().to(torch.int64)
    confs = conf_indices.torch().to(torch.int64)
    device = starts.device
    sizes = starts[1:] - starts[:-1]
    valid = (starts[:-1] >= 0) & (sizes > 0)
    if n_rows is not None:
        valid &= starts[1:] <= n_rows
    labelled = (mols >= 0) & (mols < n_mols) & (confs >= 0)
    sizes = torch.where(valid & labelled, sizes, torch.zeros_like(sizes))
    max_confs = int(confs[labelled].max().item()) + 1 if labelled.any() else 0
    max_atoms = int(sizes.max().item()) if sizes.numel() else 0

    conf_mask = torch.zeros((n_mols, max_confs), dtype=torch.bool, device=device)
    conf_mask[mols[labelled], confs[labelled]] = True
    if int(conf_mask.sum().item()) != int(labelled.sum().item()):
        raise ValueError(
            "mol_indices and conf_indices label more than one conformer with the same (molecule, conformer)"
        )
    conformer_sizes = torch.zeros((n_mols, max_confs), dtype=torch.int64, device=device)
    conformer_sizes[mols[labelled], confs[labelled]] = sizes[labelled]
    atom_mask = torch.arange(max_atoms, device=device) < conformer_sizes.unsqueeze(-1)
    return _AtomRowIndex(
        conf_mask=conf_mask,
        atom_mask=atom_mask,
        starts=starts[:-1],
        sizes=sizes,
        molecules=mols,
        conformers=confs,
        labelled=labelled,
    )


def _atom_row_gather(index: _AtomRowIndex) -> _AtomRowGather:
    """Per-atom-row positions of ``index``'s valid conformers; needed only to move per-atom values."""
    device = index.sizes.device
    first_slot = (torch.cumsum(index.sizes, 0) - index.sizes).repeat_interleave(index.sizes)
    atom = torch.arange(int(index.sizes.sum().item()), device=device, dtype=torch.int64) - first_slot
    return _AtomRowGather(
        rows=index.starts.repeat_interleave(index.sizes) + atom,
        molecule=index.molecules.repeat_interleave(index.sizes),
        conformer=index.conformers.repeat_interleave(index.sizes),
        atom=atom,
    )


def _scatter_atom_rows(
    values: "torch.Tensor", index: _AtomRowIndex, gather: _AtomRowGather, pad_value: float
) -> "torch.Tensor":
    """Pad per-atom rows ``values`` (any trailing shape) to ``(n_mols, max_confs, max_atoms, *values.shape[1:])``."""
    dense = torch.full(
        (*index.atom_mask.shape, *values.shape[1:]), pad_value, dtype=values.dtype, device=values.device
    )
    dense[gather.molecule, gather.conformer, gather.atom] = values[gather.rows]
    return dense
