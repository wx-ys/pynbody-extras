"""Particle source, membership and geometry borrowed by trusted scientific kernels.

These measurements need the original particle selection and unit context. They
can share one local numerical result without navigating the live query service.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from pynbody.array import SimArray

from .model import BinResultModel

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pynbody.snapshot import SimSnap

    from .axes import BinAxis
    from .result import BinNDResult

_Kernel = TypeVar("_Kernel", bound="Callable[..., Any]")


def borrow_values(array: np.ndarray) -> np.ndarray:
    """Share array data, isolating both writes and SimArray's unit setter."""
    # SimArray.view() forwards unit changes to its base, even on read-only
    # data. Attach the units to a fresh wrapper over a read-only buffer.
    data = np.asarray(array)
    if data.dtype.kind in "biufc":
        raw = np.asarray(data.data.toreadonly())
    else:
        # Arbitrary user columns can have dtypes without a buffer format.
        raw = data.view()
        raw.flags.writeable = False
    if not isinstance(array, SimArray):
        return raw
    view = raw.view(SimArray)
    view.units = array.units
    if array.sim is not None:
        view.sim = array.sim
    return view


def borrow_axes(axes: tuple[BinAxis, ...]) -> tuple[BinAxis, ...]:
    """Expose the materialized bounds, keeping the host's arrays and flags intact."""
    return tuple(replace(axis, mins=borrow_values(axis.mins), maxs=borrow_values(axis.maxs)) for axis in axes)


def _borrow(array: np.ndarray | None) -> np.ndarray | None:
    return None if array is None else borrow_values(array)


@dataclass(frozen=True, slots=True)
class ParticleMembership:
    """Full assignment, including unassigned rows."""

    particle_bin: np.ndarray | None
    bin_data: np.ndarray | None
    bin_indptr: np.ndarray | None


@dataclass(frozen=True, slots=True)
class _Groups:
    group: Callable[[Any, Callable[[], Any]], Any]


@dataclass(frozen=True, slots=True)
class ParticleInputs:
    """Preserve the selection and share membership arrays without exposing a result or its owner."""

    sim: SimSnap
    model: ParticleMembership
    axes: tuple[BinAxis, ...]
    shape_bins: tuple[int, ...]
    nbins: int
    columns: Mapping[str, np.ndarray]
    queries: _Groups
    _family: Callable[[str], ParticleInputs]

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def conversion_context(self) -> dict[str, float]:
        return self.sim.conversion_context()

    @property
    def mins(self) -> np.ndarray:
        return self.axes[0].mins

    @property
    def maxs(self) -> np.ndarray:
        return self.axes[0].maxs

    @property
    def centers(self) -> np.ndarray:
        return self.axes[0].centers

    @property
    def gas(self) -> ParticleInputs:
        return self._family("gas")

    @property
    def star(self) -> ParticleInputs:
        return self._family("star")


def particle_inputs(grid: BinNDResult, columns: dict[str, np.ndarray] | None = None, *, sim: SimSnap | None = None) -> ParticleInputs:
    """Borrow geometry once and defer any gas or star selection to the kernel."""
    model = getattr(grid, "model", None)
    if sim is not None and (not isinstance(model, BinResultModel) or model.sim is not sim or model.particle_bin is None):
        raise ValueError("bins must share the same particle view.")
    if not isinstance(model, BinResultModel):
        raise ValueError("bins must be a live bin result with particle membership.")
    model.require_particle_frame()
    membership = ParticleMembership(
        _borrow(model.particle_bin),
        _borrow(model.bin_data),
        _borrow(model.bin_indptr),
    )
    return ParticleInputs(
        model.sim,
        membership,
        borrow_axes(model.axes),
        model.shape_bins,
        model.nbins,
        MappingProxyType(columns or {}),
        _Groups(grid.queries.group),
        lambda family: particle_inputs(grid.gas if family == "gas" else grid.star),
    )


def particle_kernel(function: _Kernel) -> _Kernel:
    """Opt a trusted raw callback into the narrower view without wrapping its signature."""
    vars(function)["__bin_particle_inputs__"] = True
    return function


def optional_particle_inputs(grid: BinNDResult | None) -> ParticleInputs | None:
    """Integrated measurements have no bin membership."""
    return None if grid is None else particle_inputs(grid)


@dataclass(frozen=True, slots=True)
class ParticleColumn:
    """A measured column with provenance, before the host attaches its grid."""

    values: np.ndarray
    provenance: Mapping[str, Any]
