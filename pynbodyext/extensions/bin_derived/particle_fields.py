"""Circular velocity and gas fraction from particle membership."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
from pynbodyext.util.arrays import get_array

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.bins.result import BinNDResult


def _has_family(name: str) -> Callable[[Any], bool]:
    def condition(bins: Any) -> bool:
        try:
            return any(getattr(family, "name", str(family)) == name for family in bins.families())
        except Exception:
            return False

    return condition


@DEFAULT_REGISTRY.register_derived("vcirc", version=0, ndim=1, axes=("r", "rxy"))
def _vcirc(bins: BinNDResult) -> np.ndarray:
    """Estimate circular speed from the mean acceleration magnitude sampled around each midplane circle.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    At each radial centre R, return sqrt(R mean(|a|)) in km/s from eight evenly spaced
    points on the xy circle. The tree uses Plummer softening when smooth lengths are
    supplied. An outward force still contributes positively to this legacy estimator.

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

    Examples
    --------
    Use a centred, face-on snapshot sim with physical kpc positions and particle masses and smoothing lengths in smooth. This example requires the compiled gravity solver.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("rxy", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "vcirc"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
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


@DEFAULT_REGISTRY.register_derived(
    "gas_fraction", version=0, condition=_has_family("gas"), requires=("mass.sum",), allow_sph=True
)
def gas_fraction(bins: BinNDResult) -> np.ndarray:
    """Divide the gas mass by the total mass of all selected families in each bin.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    Divide gas mass by all selected mass in the cell. Missing gas in an occupied cell gives
    zero, while a zero or nonfinite total gives NaN. Use the live grid's membership and
    effective axis measures.

    Each family's mass is summed in its own cell, so the smoothed version is the
    ratio of the two *kernel-integrated* masses — a gas fraction that a cell
    borrows from its neighbours, like every other sph_render query.

    Examples
    --------
    Use a centred snapshot sim with physical kpc positions and particle masses and gas among the selected families.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("r", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "gas_fraction"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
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
