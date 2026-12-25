"""Particle source, membership and geometry borrowed by trusted scientific kernels.

These measurements need the original particle selection and unit context. They
can share one local numerical result without navigating the live query service.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np
    from pynbody.snapshot import SimSnap

    from .axes import BinAxis
    from .result import BinNDResult

_Kernel = TypeVar("_Kernel", bound="Callable[..., Any]")


def _borrow(array: np.ndarray | None) -> np.ndarray | None:
    if array is None:
        return None
    view = array.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True, slots=True)
class ParticleMembership:
    """Full assignment, including unassigned rows and the original radial bound specifications."""

    particle_bin: np.ndarray | None
    bin_data: np.ndarray | None
    bin_indptr: np.ndarray | None
    axes_specs: tuple[Any, ...]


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


def particle_inputs(grid: BinNDResult, columns: dict[str, np.ndarray] | None = None) -> ParticleInputs:
    """Borrow geometry once and defer any gas or star selection to the kernel."""
    model = grid.model
    membership = ParticleMembership(
        _borrow(model.particle_bin),
        _borrow(model.bin_data),
        _borrow(model.bin_indptr),
        getattr(model.calculator, "axes_specs", ()),
    )
    return ParticleInputs(
        model.sim,
        membership,
        model.axes,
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
