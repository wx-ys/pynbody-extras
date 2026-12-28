"""Physical six-dimensional density estimates and detached excess-mass curves."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels import _phase_space as ps
from pynbodyext.kernels._orbit_units import SPEED, vectors
from pynbodyext.kernels.catalogue import column_values, selected_rows

__all__ = ["PhaseSpaceEstimate", "PhaseSpaceCurve", "phase_space_density", "phase_space_distribution"]


class PhaseSpaceCurve(Measurement):
    """Mass, occupied phase volume and excess mass on one density grid.

    Attributes
    ----------
    thresholds : SimArray
        Increasing f₀ values in Msol kpc⁻³ (km/s)⁻³, shape (T,).
    mass_above, volume_above, count_above : arrays
        Strict upper tails in Msol, kpc³ (km/s)³ and particle counts, shape (T,).
    max_volume_fraction : ndarray
        Largest fraction of each volume tail contributed by any one particle.
        NaN for an empty tail, shape (T,).
    bin_mass, bin_volume : SimArray
        Mass and volume in (thresholds[j], thresholds[j+1]], shape (T-1,).
    excess_mass : SimArray
        Dehnen D(f₀) in Msol, shape (T,).
    resolved_mass, unresolved_mass : SimArray
        Scalar masses with finite or missing density, independent of grid limits.

    See Also
    --------
    phase_space_distribution : Compute a curve from a particle estimate.
    PhaseSpaceMixing : Evaluate common thresholds through time.

    Notes
    -----
    The tails include densities above the last threshold. Bin values are
    integrals. Divide by a linear or logarithmic bin width for a differential
    distribution. Use positive edges for logarithmic widths.

    Examples
    --------
    >>> from pynbodyext.properties import phase_space_distribution
    >>> curve = phase_space_distribution([1, 4], [2, 3], [0, 1, 4])
    >>> assert curve.excess_mass.tolist() == [5, 2.25, 0]
    """

    if TYPE_CHECKING:
        thresholds: SimArray
        mass_above: SimArray
        volume_above: SimArray
        max_volume_fraction: np.ndarray
        count_above: np.ndarray
        bin_mass: SimArray
        bin_volume: SimArray
        excess_mass: SimArray
        resolved_mass: SimArray
        unresolved_mass: SimArray


class PhaseSpaceEstimate(Measurement):
    """Local six-dimensional mass densities and sampling diagnostics in input order.

    Attributes
    ----------
    f, mass : SimArray
        Estimated density in Msol kpc⁻³ (km/s)⁻³ and source mass in Msol,
        shape (N,). Independent probes have mass=None.
    valid : ndarray
        Boolean mask of resolved estimates. Invalid estimates have NaN density.
    support_volume : SimArray
        Volume of each local kernel ellipsoid in kpc³ (km/s)³.
    position_width, velocity_width : SimArray
        Root mean square of the three projected support half-widths in
        each subspace, in kpc and km/s.
    axis_ratio : ndarray
        Longest to shortest principal axis after removing the two local
        subspace scales. Unity for a block-isotropic metric.
    neff : ndarray
        Effective count from mass times kernel weight, excluding the boundary.
    k, metric, kernel, leaf_size : int, str or tuple
        Bandwidth rank, metric specification, kernel and partition setting.

    See Also
    --------
    phase_space_density : Measure particles or probes.
    PhaseSpaceDistribution : Bind a curve to a calculator.

    Notes
    -----
    Each diagnostic follows the query rows. A small effective count
    warns that few particles carry most of the kernel mass.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import phase_space_density
    >>> x, v = np.random.default_rng(2).normal(size=(2, 100, 3))
    >>> sample = phase_space_density(x, v, np.ones(100))
    >>> assert sample.valid.all() and sample.distribution().excess_mass[0] == 100
    """

    if TYPE_CHECKING:
        f: SimArray
        mass: SimArray | None
        valid: np.ndarray
        support_volume: SimArray
        position_width: SimArray
        velocity_width: SimArray
        neff: np.ndarray
        axis_ratio: np.ndarray
        k: int
        metric: str | tuple[float, float]
        kernel: str
        leaf_size: int

    def distribution(self, thresholds: Any = None, *, rows: Any = None) -> PhaseSpaceCurve:
        """Reduce all particles or selected rows on the existing density field.

        Supply increasing physical thresholds or leave them automatic.
        A Boolean mask or unique row indices restrict the mass sum only.
        Refit the selected particles to measure a population's own density.
        """
        if self.mass is None:
            raise ValueError("Independent probes have no particle mass for a distribution.")
        if rows is None:
            return phase_space_distribution(self.f, self.mass, thresholds)
        idx = selected_rows(rows, len(self.f), "rows")
        return phase_space_distribution(self.f[idx], self.mass[idx], thresholds)


def _coordinates(position: Any, velocity: Any, context: dict[str, float]) -> np.ndarray:
    x = vectors(position, "kpc", "position", context)
    v = vectors(velocity, SPEED, "velocity", context)
    if x.ndim != 2 or v.shape != x.shape:
        raise ValueError("position and velocity must have matching shapes (N, 3).")
    return np.column_stack((x, v))


def phase_space_density(
    position: Any,
    velocity: Any = None,
    mass: Any = None,
    *,
    query: tuple[Any, Any] | None = None,
    k: int = 32,
    metric: str | tuple[Any, Any] = "adaptive",
    kernel: str = "epanechnikov",
    leaf_size: int = 256,
    batch_size: int = 4096,
    workers: int = 1,
) -> PhaseSpaceEstimate:
    """Estimate coarse-grained mass density in Cartesian position and velocity space.

    Parameters
    ----------
    position : snapshot or array-like
        Selected particles with pos, vel and mass in convertible units, or
        physical positions of shape (N, 3) in kpc.
    velocity : array-like, optional
        Velocities (N, 3) in km/s for array input.
    mass : array-like, optional
        Positive particle masses (N,) in Msol for array input.
    query : pair of arrays, optional
        Independent positions and velocities, each (Q, 3) in the same frame.
        All sources are eligible even at a coincident point. Omit to evaluate
        at every source with its own index excluded.
    k : int, default 32
        Rank of the boundary neighbour, at least two.
    metric : str or pair, default "adaptive"
        Local regularized covariance, local isotropic subspaces ("block"),
        global RMS scales ("global"), or fixed (length in kpc, speed in km/s).
    kernel : {"epanechnikov", "tophat"}, default "epanechnikov"
        Quadratic or constant kernel strictly inside the boundary.
    leaf_size : int, default 256
        Maximum target count per entropy cell before median splitting, at least 16.
    batch_size : int, default 4096
        Maximum simultaneous neighbour queries, a positive integer.
    workers : int, default 1
        Requested CPU workers for neighbour search, a positive integer.

    Returns
    -------
    PhaseSpaceEstimate
        One f in Msol kpc⁻³ (km/s)⁻³ per source or probe. Insufficient
        support, zero bandwidth or a zero kernel sum gives NaN.

    See Also
    --------
    PhaseSpaceDensity : Measure the selected snapshot in a calculator graph.
    phase_space_distribution : Compute upper tails and excess mass.

    Notes
    -----
    Unwrap periodic coordinates and choose a physical velocity frame before
    measurement. The entropy partition chooses a metric. Neighbours can cross
    all cell boundaries. In coordinates whitened by that metric, a ball of
    radius h has physical volume π³ h⁶ / 6 times the inverse transformation
    determinant. Sum mᵢ times 4(1-rᵢ²/h²) or unity inside the ball and divide
    by its volume. The effective count is (Σw)² / Σw² with mass included in w.
    Finite sampling and varying smoothing volumes can bias the tails.

    References
    ----------
    Sharma & Steinmetz (2006), §2 and Appendix A.
    Maciejewski et al. (2009), §2.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import phase_space_density
    >>> x, v = np.random.default_rng(5).normal(size=(2, 120, 3))
    >>> probe = (x[:4], v[:4])
    >>> result = phase_space_density(x, v, np.ones(120), query=probe)
    >>> assert result.f.shape == (4,) and result.mass is None
    """
    k, metric, kernel, leaf_size, batch_size, workers = ps.settings(k, metric, kernel, leaf_size, batch_size, workers)
    context: dict[str, float] = {}
    if isinstance(position, SimSnap):
        if velocity is not None or mass is not None:
            raise ValueError("Supply either a snapshot or position, velocity and mass arrays.")
        sim = position
        context.update(sim.conversion_context())
        position, velocity, mass = sim["pos"], sim["vel"], sim["mass"]
        if not all(units.has_unit(a) for a in (position, velocity, mass)):
            raise ValueError("Snapshot pos, vel and mass require convertible physical units.")
    elif velocity is None or mass is None:
        raise ValueError("Array input requires position, velocity and mass.")
    points = _coordinates(position, velocity, context)
    m = ps.masses(mass, len(points), context)
    if query is not None and (not isinstance(query, tuple) or len(query) != 2):
        raise ValueError("query requires a (position, velocity) pair.")
    probes = None if query is None else _coordinates(*query, context)
    data = ps.estimate(points, m, probes, k, metric, kernel, leaf_size, batch_size, workers)
    for name, unit in (
        ("f", ps.DENSITY),
        ("support_volume", ps.VOLUME),
        ("position_width", "kpc"),
        ("velocity_width", SPEED),
    ):
        data[name] = SimArray(data[name], unit)
    return PhaseSpaceEstimate(
        **data,
        mass=SimArray(m.copy(), "Msol") if query is None else None,
        valid=np.isfinite(np.asarray(data["f"])),
        k=k,
        metric=metric,
        kernel=kernel,
        leaf_size=leaf_size,
    )


def phase_space_distribution(f: Any, mass: Any, thresholds: Any = None) -> PhaseSpaceCurve:
    """Integrate particle mass, phase volume and Dehnen excess mass by density.

    Parameters
    ----------
    f : array-like
        Positive densities (N,) in Msol kpc⁻³ (km/s)⁻³. NaN marks unresolved rows.
    mass : array-like
        Positive masses (N,) in Msol.
    thresholds : array-like, optional
        Increasing nonnegative physical densities. The default includes zero
        and up to 64 logarithmic points spanning all resolved densities.

    Returns
    -------
    PhaseSpaceCurve
        Strict tails on the supplied grid and bin integrals between its edges.
        Missing densities contribute only to unresolved_mass.

    See Also
    --------
    phase_space_density : Estimate f from phase-space coordinates.
    PhaseSpaceDistribution : Reduce the output of a density calculator.

    Notes
    -----
    Each particle represents phase volume mᵢ/fᵢ. Sum mᵢ(1-f₀/fᵢ) for fᵢ > f₀.
    Inspect max_volume_fraction for tails dominated by one volume element.
    Accumulating positive increments from high to low density avoids
    subtracting two large integrated tails near their cutoff.

    References
    ----------
    Dehnen (2005), equation 41.

    Examples
    --------
    >>> from pynbodyext.properties import phase_space_distribution
    >>> curve = phase_space_distribution([1, 3, 5], [2, 3, 4], [0, 3, 5])
    >>> assert curve.mass_above.tolist() == [9, 4, 0]
    """
    if np.ma.is_masked(f):
        raise ValueError("Supply explicit NaN for unresolved density instead of a masked array.")
    density = column_values(f, "f", ps.DENSITY)
    if (density <= 0).any() or np.isinf(density).any():
        raise ValueError("f must contain positive finite densities or NaN.")
    m = ps.masses(mass, len(density))
    ok = np.isfinite(density)
    resolved = density[ok]
    if thresholds is None:
        grid = np.array([0.0])
        if len(resolved):
            grid = np.unique(np.r_[0.0, np.geomspace(resolved.min(), resolved.max(), 64)])
    else:
        grid = ps.thresholds(thresholds).copy()
    data = ps.upper_tails(resolved, m[ok], grid)
    for name in ("bin_mass", "mass_above", "excess_mass"):
        data[name] = SimArray(data[name], "Msol")
    for name in ("bin_volume", "volume_above"):
        data[name] = SimArray(data[name], ps.VOLUME)
    return PhaseSpaceCurve(
        **data,
        thresholds=SimArray(grid, ps.DENSITY),
        resolved_mass=SimArray(m[ok].sum(), "Msol"),
        unresolved_mass=SimArray(m[~ok].sum(), "Msol"),
    )
