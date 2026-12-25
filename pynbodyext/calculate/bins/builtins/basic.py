"""Structural bin columns registered through the public derived hook."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.model import BinResultModel
    from pynbodyext.calculate.bins.result import BinNDResult
    from pynbodyext.extensions.bin_derived.legacy import _vcirc as _vcirc, gas_fraction as gas_fraction


@DEFAULT_REGISTRY.register_derived("measure", scope="geometry")
def _bin_measure(bins: BinResultModel) -> np.ndarray:
    """Per-bin physical measure — product of each axis's effective measure.

    Respects any per-instance overrides set via
    :meth:`BinAxisAccessor.set_measure_type`.

    For a 1-D radial grid this is the shell volume; for a 1-D projected grid
    the annulus area; for a generic ND grid the product of per-axis measures.
    """
    return bins.measure


@DEFAULT_REGISTRY.register_derived("count", scope="particles")
def _count(bins: BinNDResult) -> np.ndarray:
    valid_mask = bins.valid_mask
    if not valid_mask.any():
        return np.zeros(bins.nbins, dtype=int)
    return np.bincount(bins.particle_bin[valid_mask], minlength=bins.nbins).astype(int)


@DEFAULT_REGISTRY.register_derived("density", allow_sph=True, requires=("mass.sum", "measure"))
def _density(bins: BinNDResult) -> np.ndarray:
    """Per-bin mass density: total mass divided by physical measure.

    Equivalent to ``bins["mass.sum.density"]`` and ``bins["mass.density"]``
    — all three share the same cache entry under the canonical key
    ``"mass.sum.density"``.

    For a 1-D radial profile this is the volumetric mass density
    (mass / shell_volume).  For a 1-D projected profile this is the
    surface mass density (mass / annulus_area).
    """
    return bins["mass.sum.density"]


@DEFAULT_REGISTRY.register_derived("number_density", requires=("count", "measure"), allow_sph=True)
def _number_density(bins: BinNDResult) -> np.ndarray:
    """Per-bin number density: particle count divided by physical measure.

    A pointwise ratio of two per-cell quantities, so the smoothed version is the
    kernel-integrated count over the same cell measure.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return bins["count"] / bins["measure"]


@DEFAULT_REGISTRY.register_derived("enclosed_mass", requires=("mass.sum", "count"))
def _enclosed_mass(bins: BinNDResult) -> np.ndarray:
    """Accumulate a profile's mass, preserving invalid masses in occupied shells."""
    mass = bins["mass.sum"]
    if bins.ndim == 1:
        mass = mass.copy()
        mass[bins["count"] == 0] = 0.0
    return mass.cumsum()


def __getattr__(name: str) -> Any:
    """Resolve old scientific imports without activating providers on startup."""
    if name not in ("_vcirc", "gas_fraction"):
        raise AttributeError(name)
    from pynbodyext._assembly import provider

    return provider("bin_derived", "legacy", name)


def __dir__() -> list[str]:
    return sorted([*globals(), "_vcirc", "gas_fraction"])
