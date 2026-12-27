"""Measure the steepest total density slope on detached spherical shells."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins.profiles import ProfileData, ProfilePost
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels._steepening import steepening
from pynbodyext.kernels.catalogue import quantity_value
from pynbodyext.util._integers import as_integer

_DENSITY = "Msol kpc^-3"


class DensityMinimum(Measurement):
    """A density-slope minimum and its supporting physical shell measurements.

    Attributes
    ----------
    status : str
        Only "ok" denotes a measured interior slope minimum.
    method : str
        Local cubic or truncated density model.
    settings : dict
        Reusable measurement arguments with physical limits and random seed.
    radius : SimArray
        Radius of the steepest decline in kpc, NaN for a non-detection.
    slope : float
        Minimum d ln rho / d ln r.
    interval, truncation_interval : SimArray
        Conditional 16th and 84th percentiles in kpc, NaN if unavailable.
    resample_success, truncation_success : int
        Numbers of usable slope minima and constrained truncations among
        resampled profiles, counted separately.
    r_trunc : SimArray
        Fitted inner component truncation scale in kpc or NaN.
    shell_radius, candidate_radii : SimArray
        Geometric bin centres and candidate extrema in kpc.
    density, model_density : SimArray
        Observed and fitted shell densities in solar masses per cubic kpc.
    count, effective_count : ndarray
        Raw and mass-weighted effective counts by shell.
    mask, log_slope : ndarray
        Supported shells and estimated dimensionless slopes in input order.
    parameters : dict
        Fitted lengths, densities and dimensionless shape parameters.
    rms_log_density : float
        Root mean square natural-log residual or NaN.
    warnings : tuple
        Coverage, multiple-minimum and resampling diagnostics.

    See Also
    --------
    DensitySteepening : Create the measurement on an r profile.

    Notes
    -----
    An interior slope minimum is a density feature. First orbital apocentres
    require tracked particles.

    Examples
    --------
    For a preloaded well-resolved spherical profile grid with a clear minimum,

    >>> value = grid.profile.post.density_steepening()
    >>> assert value.status == "ok" and value.slope < 0
    """

    status: str
    method: str
    settings: dict[str, object]
    radius: SimArray
    slope: float
    interval: SimArray
    truncation_interval: SimArray
    resample_success: int
    truncation_success: int
    r_trunc: SimArray
    shell_radius: SimArray
    candidate_radii: SimArray
    density: SimArray
    model_density: SimArray
    count: np.ndarray
    effective_count: np.ndarray
    mask: np.ndarray
    log_slope: np.ndarray
    parameters: dict[str, float | SimArray]
    rms_log_density: float
    warnings: tuple[str, ...]


def _range(values: tuple[float, float] | None, name: str, *, zero: bool) -> tuple[float, float] | None:
    if values is None:
        return None
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{name} needs two physical limits.")
    low, high = (quantity_value(value, "kpc", name) for value in values)
    if low < 0 or (not zero and low == 0) or low >= high:
        raise ValueError(f"{name} must have increasing physical radii.")
    return low, high


@dataclass(frozen=True)
class DensitySteepening(
    ProfilePost[DensityMinimum],
    name="density_steepening",
    requires=("mass.density", "count", "mass.disp", "measure"),
    axis="r",
):
    """Locate an interior minimum of the total spherical logarithmic density slope.

    Bind to a radial bin plan or apply to detached shell columns. Select and
    centre the desired particles first, wrapping relative positions in periodic
    data. Complete shells require material outside the halo member catalogue.

    Parameters
    ----------
    method : {"local", "truncated"}
        Local cubic log derivative (default) or a fitted truncated Einasto
        component plus an outer power law and constant background.
    search_kpc : pair, optional
        Positive physical search limits. Default to supported samples.
    coverage_kpc : pair, optional
        Known complete radial extent in physical kpc. Only whole shells
        within these limits contribute. Omission records a warning.
    window : int, default 9
        Odd number of contiguous shells in each local derivative, at least five.
    min_effective : float, default 10
        Minimum effective mass count per shell.
    min_depth : float, default 0.1
        Required slope recovery to each end of the search.
    alpha, beta : float
        Fixed inner curvature and truncation sharpness, default 0.18 and 3.
    background : float, default 0
        Fixed asymptotic density in Msol kpc^-3 in the truncated fit.
    resamples : int, default 0
        Independent shell perturbations for conditional sampling intervals.
        Use zero to disable or at least two for an interval.
    seed : int, default 0
        Nonnegative random seed for reproducible intervals.

    Returns
    -------
    DensityMinimum
        Minimum radius and truncation scale in kpc, slope, support, fit and
        uncertainty diagnostics. Only status "ok" identifies a minimum.

    See Also
    --------
    pynbodyext.properties.splashback_radius : Aggregate first apocentres in time.

    Notes
    -----
    The local estimator uses geometric centres. For unequal log widths it
    corrects the shell averages using a reference power law inferred from
    the end shells of each window. The fitted model integrates density over
    each shell and differentiates the continuous sum. A weak,
    unbracketed or gapped signal gives a non-detection. Mass dispersion yields
    N_eff = (sum m)^2 / sum m^2. Independent gamma multipliers of mean one
    and variance 1/N_eff approximate shot noise conditional on this selection.
    Truncation intervals use all constrained refits, including those without
    a detected slope minimum. The intervals omit correlated structure,
    centring, model choice and incompleteness.
    Both radii describe density, without a dynamical classification.

    References
    ----------
    Diemer & Kravtsov (2014), arXiv:1401.1216.
    Diemer (2023), MNRAS 519, 3292, equations 9 and 10.

    Examples
    --------
    >>> import numpy as np
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(dm=20)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = np.arange(1, 21)
    >>> sim["mass"][:] = 1
    >>> shells = Bin1D("r", edges=np.geomspace(0.5, 21, 21))
    >>> result = shells.profile.post.density_steepening()(sim.dm)
    >>> assert result.status == "insufficient_data" and np.isnan(result.radius)
    """

    method: str = "local"
    search_kpc: tuple[float, float] | None = None
    coverage_kpc: tuple[float, float] | None = None
    window: int = 9
    min_effective: float = 10
    min_depth: float = 0.1
    alpha: float = 0.18
    beta: float = 3
    background: float = 0
    resamples: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.method not in ("local", "truncated"):
            raise ValueError("method must be local or truncated.")
        object.__setattr__(self, "search_kpc", _range(self.search_kpc, "search_kpc", zero=False))
        object.__setattr__(self, "coverage_kpc", _range(self.coverage_kpc, "coverage_kpc", zero=True))
        for name, minimum in (("window", 5), ("resamples", 0), ("seed", 0)):
            object.__setattr__(self, name, as_integer(getattr(self, name), name, minimum))
        if self.resamples == 1:
            raise ValueError("Use zero or at least two resamples.")
        if self.window % 2 == 0:
            raise ValueError("window must be odd.")
        for name in ("min_effective", "min_depth", "alpha", "beta", "background"):
            unit = _DENSITY if name == "background" else "1"
            object.__setattr__(self, name, quantity_value(getattr(self, name), unit, name))
        if self.min_effective < 1 or self.min_depth < 0 or self.background < 0:
            raise ValueError("Require min_effective >= 1, nonnegative min_depth and background.")
        if not 0.02 <= self.alpha <= 1 or not 0.5 <= self.beta <= 12:
            raise ValueError("Use 0.02 <= alpha <= 1 and 0.5 <= beta <= 12.")

    def process(self, value: ProfileData) -> DensityMinimum:
        """Convert the detached geometry and mass moments to fixed physical units."""
        count = np.asarray(value.columns["count"])
        if count.ndim != 1 or count.dtype.kind not in "iu" or np.any(count < 0):
            raise ValueError("Require nonnegative integer shell counts.")

        def physical(array: SimArray, unit: str) -> np.ndarray:
            if array.shape != count.shape or array.dtype.kind not in "iuf" or not units.has_unit(array):
                raise ValueError("Require aligned, unit-bearing real spherical measurements.")
            return np.asarray(array, dtype=float) * array.units.ratio(unit, **value.context)

        lower = physical(value.lower, "kpc")
        upper = physical(value.upper, "kpc")
        volume = physical(value.columns["measure"], "kpc^3")
        if (
            not np.all(np.isfinite(lower) & np.isfinite(upper) & (lower >= 0) & (lower < upper))
            or np.any(lower[1:] < upper[:-1])
            or not np.allclose(volume, 4 * np.pi / 3 * (upper**3 - lower**3), rtol=1e-5, atol=0)
        ):
            raise ValueError("Require ordered, non-overlapping spherical shell volumes.")
        density = physical(value.columns["mass.density"], _DENSITY)
        dispersion = physical(value.columns["mass.disp"], "Msol")
        if np.any((count > 0) & ((dispersion < 0) | (density < 0))):
            raise ValueError("Require nonnegative mass density and dispersion.")
        supported = (count > 0) & np.isfinite(density) & (density > 0) & np.isfinite(dispersion)
        effective = np.zeros(len(count))
        mean = density[supported] * volume[supported] / count[supported]
        effective[supported] = count[supported] / (1 + (dispersion[supported] / mean) ** 2)
        data = steepening(
            lower,
            upper,
            density,
            effective,
            method=self.method,
            search=self.search_kpc,
            coverage=self.coverage_kpc,
            window=self.window,
            min_effective=self.min_effective,
            min_depth=self.min_depth,
            alpha=self.alpha,
            beta=self.beta,
            background=self.background,
            resamples=self.resamples,
            seed=self.seed,
        )
        for name in ("radius", "interval", "r_trunc", "truncation_interval", "shell_radius", "candidate_radii"):
            data[name] = SimArray(data[name], "kpc")
        params = data["parameters"]
        for name in params:
            if name in ("r_t", "r_s", "pivot"):
                params[name] = SimArray(params[name], "kpc")
            elif name in ("rho_s", "outer_amplitude", "background"):
                params[name] = SimArray(params[name], _DENSITY)
        data["model_density"] = SimArray(data["model_density"], _DENSITY)
        data["warnings"] = tuple(data["warnings"])
        return DensityMinimum(
            **data,
            method=self.method,
            settings=asdict(self),
            count=count.copy(),
            effective_count=effective,
            density=SimArray(density, _DENSITY),
        )
