"""Structural bin columns registered through the public derived hook."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.model import BinResultModel
    from pynbodyext.calculate.bins.result import BinNDResult


@DEFAULT_REGISTRY.register_derived("measure", _builtin=True, scope="geometry")
def _bin_measure(bins: BinResultModel) -> np.ndarray:
    """Multiply the effective physical measures of the bin axes to obtain each cell's extent.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    Multiply the per-axis measures. For radial edges a and b the defaults are 4π(b³−a³)/3 on
    r shells and π(b²−a²) on rxy rings. Use the live grid's membership and effective axis
    measures.

    Respects any per-instance overrides set via
    :meth:`BinAxisAccessor.set_measure_type`.

    For a 1-D radial grid this is the shell volume; for a 1-D projected grid
    the annulus area; for a generic ND grid the product of per-axis measures.

    Examples
    --------
    Use a centred snapshot sim with physical kpc positions and particle masses and gas among the selected families.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("r", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "measure"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    return bins.measure


@DEFAULT_REGISTRY.register_derived("count", _builtin=True, scope="particles")
def _count(bins: BinNDResult) -> np.ndarray:
    """Count particles assigned to each bin, returning zero for empty bins.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    Sum one per assigned particle without mass weighting. Empty cells give zero and
    particles outside all cells are excluded. Use the live grid's membership and effective
    axis measures.

    Examples
    --------
    Use a centred snapshot sim with physical kpc positions and particle masses and gas among the selected families.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("r", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "count"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    valid_mask = bins.valid_mask
    if not valid_mask.any():
        return np.zeros(bins.nbins, dtype=int)
    return np.bincount(bins.particle_bin[valid_mask], minlength=bins.nbins).astype(int)


@DEFAULT_REGISTRY.register_derived("density", _builtin=True, allow_sph=True, requires=("mass.sum", "measure"))
def _density(bins: BinNDResult) -> np.ndarray:
    """Divide the summed particle mass by each bin's physical measure.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    Sum mass per cell and divide by its measure. With physical kpc axes and Msol masses this
    gives Msol/kpc³ on r shells or Msol/kpc² on rxy rings. Use the live grid's membership
    and effective axis measures.

    Equivalent to ``bins["mass.sum.density"]`` and ``bins["mass.density"]``
    — all three share the same cache entry under the canonical key
    ``"mass.sum.density"``.

    For a 1-D radial profile this is the volumetric mass density
    (mass / shell_volume).  For a 1-D projected profile this is the
    surface mass density (mass / annulus_area).

    Examples
    --------
    Use a centred snapshot sim with physical kpc positions and particle masses and gas among the selected families.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("r", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "density"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    return bins["mass.sum.density"]


@DEFAULT_REGISTRY.register_derived("number_density", _builtin=True, requires=("count", "measure"), allow_sph=True)
def _number_density(bins: BinNDResult) -> np.ndarray:
    """Divide the particle count by each bin's physical measure.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    Divide the unweighted count by cell measure, giving inverse volume on spherical shells
    and inverse area on projected rings. Use the live grid's membership and effective axis
    measures.

    A pointwise ratio of two per-cell quantities, so the smoothed version is the
    kernel-integrated count over the same cell measure.

    Examples
    --------
    Use a centred snapshot sim with physical kpc positions and particle masses and gas among the selected families.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("r", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "number_density"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return bins["count"] / bins["measure"]


@DEFAULT_REGISTRY.register_derived("enclosed_mass", _builtin=True, requires=("mass.sum", "count"))
def _enclosed_mass(bins: BinNDResult) -> np.ndarray:
    """Accumulate the measured mass in bin order, treating empty profile shells as zero.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    The prefix sum of binned masses starts at the first edge. A 1D empty shell adds zero.
    Unbinned interior mass is excluded, so start at zero for a complete spherical mass
    profile. Use the live grid's membership and effective axis measures.

    Examples
    --------
    Use a centred snapshot sim with physical kpc positions and particle masses and gas among the selected families.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("r", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "enclosed_mass"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    mass = bins["mass.sum"]
    if bins.ndim == 1:
        mass = mass.copy()
        mass[bins["count"] == 0] = 0.0
    return mass.cumsum()
