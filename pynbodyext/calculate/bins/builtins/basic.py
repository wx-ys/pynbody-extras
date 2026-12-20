"""Legacy bin columns registered through the public derived hook."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.util.arrays import get_array

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.bins.model import BinResultModel


def _has_family(name: str) -> Callable[[Any], bool]:
    def condition(bins: Any) -> bool:
        try:
            return any(getattr(family, "name", str(family)) == name for family in bins.families())
        except Exception:
            return False

    return condition


@BinNDResult.register_derived("measure", scope="geometry")
def _bin_measure(bins: BinResultModel) -> np.ndarray:
    """Per-bin physical measure — product of each axis's effective measure.

    Respects any per-instance overrides set via
    :meth:`BinAxisAccessor.set_measure_type`.

    For a 1-D radial grid this is the shell volume; for a 1-D projected grid
    the annulus area; for a generic ND grid the product of per-axis measures.
    """
    return bins.measure


@BinNDResult.register_derived("count", scope="particles")
def _count(bins: BinNDResult) -> np.ndarray:
    valid_mask = bins.valid_mask
    if not valid_mask.any():
        return np.zeros(bins.nbins, dtype=int)
    return np.bincount(bins.particle_bin[valid_mask], minlength=bins.nbins).astype(int)


@DEFAULT_REGISTRY.register_derived("vcirc", ndim=1, axes=("r", "rxy"))
def _vcirc(bins: BinNDResult) -> np.ndarray:
    """Per-bin circular velocity from the gravitational field.

    Available on 1-D radial (``r`` / ``rxy``) profiles only.  For each bin
    radius ``R`` the magnitude of the gravitational acceleration is evaluated
    at a set of points on the mid-plane circle of radius ``R`` (averaging a few
    azimuthal samples so a lumpy distribution does not bias one azimuth), then
    ``sqrt(<|a|> * R)`` is returned.

    The acceleration is computed by the gravity backend (``tree`` by default)
    from ``sim['pos']``, ``sim['mass']`` and ``sim['smooth']`` — i.e. the
    particles of :attr:`~BinNDResult.sim`.  For a spherically symmetric mass
    distribution this equals ``sqrt(G * M_enc(<R) / R)``, the classic
    circular (rotation) velocity.

    Returns a :class:`pynbody.array.SimArray` in ``km s**-1``.

    Raises
    ------
    ImportError
        If the compiled ``pynbodyext._native`` extension (the gravity backend)
        is not available.  ``vcirc`` stays listed on radial profiles so it can
        be discovered; calling it without the extension names what is missing.
    """
    from pynbody.array import SimArray

    from pynbodyext.util import deps

    # Read the flag at call time (not import time) so tests can monkeypatch it.
    if not deps.GRAVITY_NATIVE_AVAILABLE:
        raise ImportError(
            "bins['vcirc'] needs the compiled pynbodyext._native extension (the gravity backend). "
            + deps.native_unavailable_reason(),
            name=deps.NATIVE_MODULE,
        ) from deps.native_import_error()

    from pynbodyext.gravity import KernelKind, calculate_acceleration

    sim = bins.sim
    centers = bins.centers

    # Bin-center radii as a unit-bearing array (kpc for a physical r/rxy
    # profile).  Keep the axis units if present so the kpc→km conversion is
    # exact; otherwise fall back to the snapshot's position units.
    if isinstance(centers, SimArray):
        radii_arr = centers
        radii = np.asarray(centers)
    else:
        radii = np.asarray(centers)
        radii_arr = SimArray(radii, units=sim["pos"].units)

    # Sample the mid-plane circle at each bin radius.
    n_azimuth = 8
    angles = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    rr = np.repeat(radii, n_azimuth)
    aa = np.tile(angles, radii.size)
    points = np.zeros((rr.size, 3), dtype=float)
    points[:, 0] = rr * np.cos(aa)
    points[:, 1] = rr * np.sin(aa)

    softening = get_array(sim, "smooth")
    # A softening kernel must accompany any softening length (KernelKind.No is
    # only valid with no softenings).  Plummer with eps=0 reduces to Newtonian,
    # so it is exact whenever sim['smooth'] is present.
    kernel = KernelKind.Plummer if softening is not None else KernelKind.No
    acc = calculate_acceleration(sim, positions=points, softening=softening, method="tree", kernel=kernel, theta=0.7)
    # |a| in km s**-2, averaged over the azimuthal samples at each radius.
    acc_mag = np.linalg.norm(np.asarray(acc), axis=1)
    mean_a = acc_mag.reshape(radii.size, n_azimuth).mean(axis=1)

    # vcirc = sqrt(|a| * R): a is km/s**2, so R must be in km for the product
    # to yield km**2/s**2 (and sqrt → km/s).
    R_km = np.asarray(radii_arr.in_units("km"))
    with np.errstate(divide="ignore", invalid="ignore"):
        vcirc = np.sqrt(mean_a * R_km)

    out = SimArray(vcirc, units="km s**-1")
    out.sim = sim
    return out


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


@DEFAULT_REGISTRY.register_derived("gas_fraction", condition=_has_family("gas"), requires=("mass.sum",), allow_sph=True)
def gas_fraction(bins: BinNDResult) -> np.ndarray:
    """Per-bin gas mass fraction, available through :attr:`sph_render` too.

    Each family's mass is summed in its own cell, so the smoothed version is the
    ratio of the two *kernel-integrated* masses — a gas fraction that a cell
    borrows from its neighbours, like every other sph_render query.
    """
    gas_mass_sum = bins.gas["mass.sum"]
    total_mass_sum = bins["mass.sum"]
    numerator: np.ndarray = np.nan_to_num(np.asarray(gas_mass_sum).ravel(), nan=0.0)
    denominator: np.ndarray = np.asarray(total_mass_sum).ravel()
    values = np.full(bins.nbins, np.nan, dtype=float)
    valid = np.isfinite(denominator) & (denominator != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        values[valid] = numerator[valid] / denominator[valid]
    return values
