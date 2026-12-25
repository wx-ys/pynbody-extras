"""Smooth-window bar measurements following Dehnen, Semczuk & Schönrich (2023).

The reference for automatic region selection is patternSpeed 0.6.3. Its
overlapping intervals have rank-based endpoints. They cannot be represented by
a partition assigning each star to exactly one radial bin.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._dynamics import _project
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import _physical, _real_scalar, gas_scalar

__all__ = ["DehnenBar", "DehnenResult"]

_RATE = "km s^-1 kpc^-1"
_FLOOR = 1e-12


class DehnenResult(Measurement):
    """Report a windowed harmonic's orientation, rate and sampling uncertainty.

    Attributes
    ----------
    detected : bool
        True for a measurable mode in the selected region. A fixed window
        bypasses automatic bar detection.
    method, version : str
        Estimator ``"dehnen"`` and reference implementation version ``"0.6.3"``.
    selection : {"fft", "direct", "fixed"}
        Automatic search method or an imposed radial window.
    reason : str or None
        Failure code such as ``"too_few_particles"`` or ``"weak_signal"``,
        or None on success.
    mode : int
        Positive harmonic order measured in the final window.
    count : int
        Number of particles selected for the final window, zero if absent.
    R0, Rm, R1 : SimArray
        Effective inner edge, centre and outer edge in kpc.
    angle, angle_error : SimArray
        Orientation in [0, 2 pi / mode) and its standard error, both in rad.
    pattern_speed, pattern_speed_error : SimArray
        Signed rate and its standard error in km s^-1 kpc^-1. Positive
        rotation is from +x to +y in the supplied frame.
    angle_speed_correlation : float
        Correlation of angle and rate errors, NaN if either error is zero.
    disc : dict, optional
        Overlapping search windows, available with diagnostics after an
        automatic search. Direct analysis includes errors by window.
    moments : dict, optional
        Fixed-window mean and covariance when computed with diagnostics.
        ``rotating`` stores the reference rate and corresponding moments
        after subtracting it.

    See Also
    --------
    DehnenBar : Choose the region and measure the particle flux term.

    Notes
    -----
    Check ``detected`` before interpreting the angle or rate. Both and their
    errors are NaN on failure. Errors condition on the window and frame.
    Diagnostics retain no snapshot reference.

    Examples
    --------
    For a centred, face-on stellar sample ``sim``, inspect a fixed window.

    >>> from pynbodyext.properties import DehnenBar
    >>> result = DehnenBar(region=(0, 4, 2), diagnostics=True)(sim)
    >>> result.selection
    'fixed'
    >>> uncertainty = result.pattern_speed_error if result.detected else None
    """

    # Measurement.restore keys use the historical path, including before facade import.
    __source_module__ = __name__

    __module__ = "pynbodyext.properties.bar_pattern_speed"

    detected: bool
    method: str
    version: str
    selection: str
    reason: str | None
    mode: int
    count: int
    R0: SimArray
    Rm: SimArray
    R1: SimArray
    angle: SimArray
    angle_error: SimArray
    pattern_speed: SimArray
    pattern_speed_error: SimArray
    angle_speed_correlation: float
    disc: dict[str, Any]
    moments: dict[str, Any]


@dataclass(frozen=True)
class _Sample:
    r2: np.ndarray
    direction: np.ndarray
    mass: np.ndarray
    dr2: np.ndarray
    omega: np.ndarray
    identity: str

    @classmethod
    def read(cls, sim: SimSnap) -> "_Sample":
        pos = _physical(sim, "pos", "kpc")
        vel = _physical(sim, "vel", "km s^-1")
        mass = gas_scalar(sim, "mass", "Msol")
        r2 = pos[:, 0] ** 2 + pos[:, 1] ** 2
        usable = np.flatnonzero((r2 > 0) & (mass > 0))
        order = usable[np.argsort(r2[usable])]
        # Identify the actual selected rows, planar frame and rank order. No
        # snapshot or per-particle data travel with the diagnostic window table.
        positions, velocities = pos[order, :2], vel[order, :2]
        x, y = positions.T
        vx, vy = velocities.T
        weights = mass[order]
        digest = sha256()
        for array in (order, x, y, vx, vy, weights):
            digest.update(np.ascontiguousarray(array).data)
        rr = r2[order]
        dr2 = 2 * _project(velocities, positions)
        omega = _project(velocities, positions[:, ::-1] * [-1, 1]) / rr
        return cls(rr, (x + 1j * y) / np.sqrt(rr), weights, dr2, omega, digest.hexdigest())


def _edges(r2: np.ndarray, start: int, stop: int) -> tuple[float, float]:
    """Reproduce 0.6.3's edge conventions in R², including its last window."""
    left = 0.0 if start == 0 else 0.5 * (r2[start - 1] + r2[start])
    right = 0.5 * (r2[stop - 1] + r2[stop]) if stop < len(r2) else 0.5 * (3 * r2[-1] + r2[-2])
    return float(left), float(right)


def _centre(r2: np.ndarray, start: int, stop: int) -> float:
    # Reference ranks use the upper middle sample for even lengths and
    # interpolate towards the following sample for odd lengths.
    rank, odd = divmod(start + stop, 2)
    return float(np.sqrt((r2[rank] + r2[rank + odd]) / 2))


def _intervals(r2: np.ndarray, config: "DehnenBar") -> np.ndarray:
    n = len(r2)
    lower = config.min_bin_particles
    bounds = [0]
    while bounds[-1] + 2 * lower < n:
        start = bounds[-1]
        limit = r2[start] * 10 ** (2 * config.max_bin_dex)
        stop = min(int(np.searchsorted(r2, limit)), start + config.max_bin_particles)
        # A lone final rank has neither an upper neighbour for the centre
        # convention nor a sample variance. Leave it one full primary window.
        if stop == n - 1:
            stop = n - lower
        bounds.append(max(start + lower, stop))
    if bounds[-1] < n:
        bounds.append(n)
    intervals = np.column_stack((bounds[:-1], bounds[1:]))
    for _ in range(config.overlap_depth):
        interleaved = np.empty((2 * len(intervals) - 1, 2), dtype=int)
        interleaved[::2] = intervals
        interleaved[1::2] = (intervals[1:] + intervals[:-1]) // 2
        intervals = interleaved
    return intervals


def _direct(mass: np.ndarray, direction: np.ndarray, modes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direct top-hat harmonics and linearized standard errors.

    Projecting each sample on the mean direction gives the Jacobian
    contractions for amplitude and orientation, including weight covariance.
    """
    series = np.empty(len(modes), complex)
    amplitude_error = np.full(len(modes), np.nan)
    angle_error = np.full(len(modes), np.nan)
    weights = mass / mass.sum()
    correction = np.sqrt(len(mass) / (len(mass) - 1))
    for j, m in enumerate(modes):
        waves = weights * direction**m
        series[j] = waves.sum()
        amplitude = abs(series[j])
        if amplitude > _FLOOR:
            aligned = waves * (series[j].conjugate() / amplitude)
            amplitude_error[j] = correction * np.linalg.norm(aligned.real - weights * amplitude)
            angle_error[j] = correction * np.linalg.norm(aligned.imag) / (m * amplitude)
    return series, amplitude_error, angle_error


def analyse_disc(sample: _Sample, config: "DehnenBar") -> dict[str, Any]:
    """Measure overlapping intervals once, retaining enough data for reselection."""
    rr = sample.r2
    intervals = _intervals(rr, config)
    start, stop = intervals.T
    ranks = (start + stop) // 2
    modes = np.arange(1, config.max_mode + 1)
    radii = np.array([_centre(rr, a, b) for a, b in intervals])
    edges = np.array([_edges(rr, a, b) for a, b in intervals])
    density = np.full(len(start), np.nan)
    density_error = np.full_like(density, np.nan)
    coefficients = np.empty((len(start), len(modes)), complex)
    amplitude_error = np.empty(coefficients.shape)
    angle_error = np.empty_like(amplitude_error)
    if config.analysis == "fft":
        # The reference assigns the nearest azimuthal cell in single precision.
        nphi = 1 << (2 * int(config.max_mode) - 1).bit_length()
        azimuth = np.angle(sample.direction.astype(np.complex64))
        cells = ((azimuth * np.float32(nphi / (2 * np.pi)) + 0.5) % nphi).astype(np.intp)
    for row, (a, b) in enumerate(intervals):
        mass = sample.mass[a:b]
        area = np.pi * (edges[row, 1] - edges[row, 0])
        if area > 0:
            density[row] = mass.sum() / area
        if config.analysis == "fft":
            pixels = np.bincount(cells[a:b], weights=mass, minlength=nphi)
            coefficients[row] = np.fft.rfft(pixels)[modes].conj() / mass.sum()
        else:
            coefficients[row], amplitude_error[row], angle_error[row] = _direct(mass, sample.direction[a:b], modes)
            if area > 0:
                density_error[row] = mass.std(ddof=1) * np.sqrt(len(mass)) / area
    amplitudes = abs(coefficients)
    angles = np.mod(np.angle(coefficients), 2 * np.pi)
    angles[angles == 2 * np.pi] = 0  # A tiny negative phase can round up to the period.
    angles[amplitudes <= _FLOOR] = np.nan
    table: dict[str, Any] = {
        "sample_id": sample.identity,
        "sample_size": len(rr),
        "median_radius": SimArray(_centre(rr, 0, len(rr)), "kpc"),
        "start": start,
        "stop": stop,
        "radius": SimArray(radii, "kpc"),
        "r_min": SimArray(np.sqrt(edges[:, 0]), "kpc"),
        "r_max": SimArray(np.sqrt(edges[:, 1]), "kpc"),
        "before_midpoint": SimArray(rr[ranks - 1], "kpc^2"),
        "at_midpoint": SimArray(rr[ranks], "kpc^2"),
        "surface_density": SimArray(density, "Msol kpc^-2"),
        "modes": modes,
        "amplitude": amplitudes,
        "angle": SimArray(angles / modes, "rad"),
        "analysis": config.analysis,
    }
    if config.analysis == "direct":
        table.update(
            surface_density_error=SimArray(density_error, "Msol kpc^-2"),
            amplitude_error=amplitude_error,
            angle_error=SimArray(angle_error, "rad"),
        )
    return table


def _grow(score: np.ndarray, psi: np.ndarray, peak: int, config: "DehnenBar") -> tuple[int, int]:
    """Advance the candidate with smaller angular spread, preferring outer ties."""
    # Undefined directions cannot join the region or contaminate the
    # unwrapping of the contiguous, well-defined directions around the peak.
    angles = np.unwrap(2 * np.where(np.isfinite(psi), psi, 0)) / 2
    low = high = angles[peak]
    ends = [peak, peak]

    def candidate(i: int) -> float:
        if 0 <= i < len(score) and score[i] > config.min_strength:
            return max(high, angles[i]) - min(low, angles[i])
        return np.inf

    # The 0.6.3 search scores a candidate as it enters the frontier.
    spreads = [candidate(peak - 1), candidate(peak + 1)]
    limit = np.deg2rad(config.phase_tolerance_deg)
    while min(spreads) < limit:
        side = int(spreads[1] <= spreads[0])
        step = 2 * side - 1
        ends[side] += step
        index = ends[side]
        spreads[side] = candidate(index + step)
        low, high = min(low, angles[index]), max(high, angles[index])
    return ends[0], ends[1]


def find_region(table: Mapping[str, Any], config: "DehnenBar") -> dict[str, Any]:
    """Identify a candidate from the table alone, including after portable replay."""
    amps = table["amplitude"]
    score = np.linalg.norm(amps[:, 1::2], axis=1) - np.linalg.norm(amps[:, ::2], axis=1)
    radius = np.asarray(table["radius"].in_units("kpc"))
    density = np.asarray(table["surface_density"].in_units("Msol kpc^-2"))
    psi = np.asarray(table["angle"].in_units("rad"))[:, 1]
    score[~np.isfinite(density) | ~np.isfinite(psi)] = -np.inf
    eligible = np.flatnonzero(np.isfinite(score))
    if config.max_radius_median is not None:
        limit = config.max_radius_median * float(table["median_radius"].in_units("kpc"))
        eligible = eligible[radius[eligible] < limit]
    if not len(eligible):
        return {"reason": "no_search_window"}
    peak = int(eligible[score[eligible].argmax()])
    if score[peak] < config.min_peak_strength:
        return {"reason": "weak_peak"}
    first, last = _grow(score, psi, peak, config)
    rank = (table["start"] + table["stop"]) // 2
    start, stop = int(rank[first]), int(rank[last])
    if stop - start < config.min_bar_particles:
        return {"reason": "too_few_particles"}
    before = np.asarray(table["before_midpoint"].in_units("kpc^2"))
    after = np.asarray(table["at_midpoint"].in_units("kpc^2"))
    if 0.5 * np.log10(before[last] / after[first]) < config.min_bar_dex:
        return {"reason": "short_region"}
    inside = slice(first, last + 1)
    weighted_peak = first + np.argmax(score[inside] * radius[inside] * density[inside])
    return {
        "sample_id": table["sample_id"],
        "start": start,
        "stop": stop,
        "R0": SimArray(np.sqrt((before[first] + after[first]) / 2), "kpc"),
        "Rm": SimArray(np.sqrt(radius[peak] * radius[weighted_peak]), "kpc"),
        "R1": SimArray(np.sqrt((before[last] + after[last]) / 2), "kpc"),
    }


def _fixed_region(sample: _Sample, region: tuple[float, ...]) -> dict[str, Any]:
    rr = sample.r2
    start, stop = map(int, np.searchsorted(rr, np.square(region[:2])))
    if stop - start < 2:
        return {"reason": "too_few_particles"}
    left, right = _edges(rr, start, stop)
    centre = region[2] if len(region) == 3 else _centre(rr, start, stop)
    return {
        "sample_id": sample.identity,
        "start": start,
        "stop": stop,
        "R0": SimArray(np.sqrt(left), "kpc"),
        "Rm": SimArray(centre, "kpc"),
        "R1": SimArray(np.sqrt(right), "kpc"),
    }


def window_moments(sample: _Sample, region: Mapping[str, Any], mode: int) -> dict[str, Any]:
    """Joint moments of the five particle contributions in equations A2–A3."""
    if region["sample_id"] != sample.identity:
        raise ValueError("Bar region and particle selection, order or frame differ.")
    start, stop = region["start"], region["stop"]
    if not 0 <= start < stop <= len(sample.r2) or stop - start < 2:
        raise ValueError("A bar window needs at least two particles from the selected sample.")
    radii = {k: region[k].in_units("kpc") for k in ("R0", "Rm", "R1")}
    left, centre, right = np.square(list(radii.values()))
    if not left < centre < right:
        return {"reason": "degenerate_window"}
    selected = slice(start, stop)
    offset = sample.r2[selected] - centre
    scale = np.where(offset < 0, left - centre, right - centre)
    q = offset / scale
    weight = 2 * (1 - q) ** 2 * (1 + 2 * q)
    flux = -12 * q * (1 - q) * sample.dr2[selected] / scale
    wave = sample.mass[selected] * sample.direction[selected] ** mode
    value = wave * weight
    omega = sample.omega[selected]

    def moments(reference: float) -> dict[str, np.ndarray]:
        relative = omega - reference
        bound = 4 * np.finfo(float).eps * (np.abs(omega) + abs(reference))
        relative[np.abs(relative) <= bound] = 0
        derivative = wave * (flux + 1j * mode * relative * weight)
        parts = np.vstack((sample.mass[selected] * weight, value.real, value.imag, derivative.real, derivative.imag))
        return {"mean": parts.mean(axis=1), "covariance": np.cov(parts, ddof=1)}

    # In nearly rigid rotation the inertial covariance loses the small
    # fluctuations when large terms cancel. Accumulate the same moments in
    # a rotating frame before squaring. A common rate changes no uncertainty.
    reference = float(np.median(omega))
    return {
        **radii,
        "sample_id": sample.identity,
        "mode": mode,
        "count": stop - start,
        "start": start,
        "stop": stop,
        **moments(0.0),
        "rotating": {"rate": SimArray(reference, _RATE), **moments(reference)},
        "units": ("Msol", "Msol", "Msol", f"Msol {_RATE}", f"Msol {_RATE}"),
    }


def propagate_errors(moments: Mapping[str, Any]) -> dict[str, Any]:
    """Apply equations A4–A5 to the mean and its full covariance at a fixed window."""
    n, m = moments["count"], moments["mode"]
    frame = moments.get("rotating", moments)
    total, c, s, dc, ds = frame["mean"]
    modulus = np.hypot(c, s)
    if n < 2:
        return {"reason": "too_few_particles"}
    if total <= 0 or modulus <= _FLOOR * total:
        return {"reason": "weak_signal"}
    divisor = m * modulus**2
    speed = (c * ds - s * dc) / divisor
    jacobian = np.array([[0, -s, c, 0, 0], [0, ds - 2 * m * c * speed, -dc - 2 * m * s * speed, -s, c]]) / divisor
    covariance = np.asarray(frame["covariance"]) / n
    propagated = jacobian @ covariance @ jacobian.T
    # Exact rigid rotation can make the second variance vanish by cancellation.
    # Compare its residual against the size of the contracted terms.
    bound = 32 * np.finfo(float).eps * np.diag(abs(jacobian) @ abs(covariance) @ abs(jacobian).T)
    variance = np.diag(propagated)
    errors = np.sqrt(np.where(abs(variance) <= bound, 0, variance))
    correlation = np.nan
    if np.all(errors > 0):
        correlation = float(np.clip(propagated[0, 1] / np.prod(errors), -1, 1))
    if "rotating" in moments:
        speed += float(frame["rate"].in_units(_RATE))
    phase = np.mod(np.arctan2(s, c), 2 * np.pi)
    return {
        "angle": SimArray(0.0 if phase == 2 * np.pi else phase / m, "rad"),
        "angle_error": SimArray(errors[0], "rad"),
        "pattern_speed": SimArray(speed, _RATE),
        "pattern_speed_error": SimArray(errors[1], _RATE),
        "angle_speed_correlation": correlation,
    }


@PropertyBase.dataclass
class DehnenBar(PropertyBase[DehnenResult]):
    """Measure a disc harmonic's pattern speed including flux through a smooth radial window.

    Centre the stellar sample, subtract its bulk velocity and align the
    disc with the xy plane. Supply finite ``pos``, ``vel`` and nonnegative
    ``mass`` convertible to kpc, km s^-1 and Msol. Only positive masses
    off the symmetry axis contribute. Saved annular amplitudes and angles
    alone cannot recover the particle flux term.

    Parameters
    ----------
    mode : int, default 2
        Positive harmonic order for the final measurement. Automatic
        selection always uses the m=2 orientation.
    region : tuple of float or None, default None
        Set ``(inner, outer)`` or ``(inner, outer, centre)`` in kpc to bypass
        detection. Radii select ranks in [inner, outer). The effective
        edges follow the reference's squared-radius convention. Omit the
        centre to infer it from the middle ranks.
    analysis : {"fft", "direct"}, default "fft"
        Search using an azimuthal grid or exact particle angles. The direct
        search also estimates errors in each overlapping window.
    diagnostics : bool, default False
        Retain the search table and final moments when computed.
    max_mode : int, default 6
        Highest harmonic in the automatic search score, at least 2.
    min_bin_particles : int, default 4000
        Minimum primary search window population, at least 101.
    max_bin_particles : int, default 32000
        Target upper count for primary windows, at least ``min_bin_particles``.
    max_bin_dex : float, default 0.05
        Target upper logarithmic radial width in (0, 0.2] dex. The minimum
        population and final window can override the width and count targets.
    overlap_depth : int, default 3
        Number of times to interleave windows halfway between adjacent ranks.
    max_radius_median : float or None, default 2.4
        Search for a peak strictly inside this multiple of the sample's
        median radius. None allows all radii.
    min_peak_strength : float, default 0.1
        Minimum peak score, above ``min_strength`` and at most 0.4.
    min_strength : float, default 0.025
        Nonnegative score that adjacent windows must exceed.
    phase_tolerance_deg : float, default 10
        Angular spread threshold for extending the region, in [2, 20] degrees.
    min_bar_dex : float, default 0.2
        Minimum logarithmic radial span for automatic detection, in dex.
    min_bar_particles : int, default 50000
        Minimum population for automatic detection, at least 1000.

    Returns
    -------
    DehnenResult
        Check ``detected`` and ``reason`` on ``.run(sim).value``. On success
        ``reason`` is None. Read the signed ``pattern_speed`` and its standard
        error ``pattern_speed_error`` in km s^-1 kpc^-1, and ``angle`` and
        ``angle_error`` in rad. The dimensionless ``angle_speed_correlation``
        is NaN if either error vanishes.

        Record ``method="dehnen"``, reference ``version="0.6.3"``, harmonic
        ``mode``, ``selection`` ("fixed", "fft" or "direct") and particle
        ``count`` in the final window. The effective inner edge ``R0``, centre
        ``Rm`` and outer edge ``R1`` are in kpc. If no window was selected,
        count is zero and these radii are NaN. With ``diagnostics=True``,
        ``moments`` holds the final particle moments when computed and
        ``disc`` holds the search table only for an automatic search.

    See Also
    --------
    FourierModes : Differentiate each ring's harmonic at fixed membership.
    BarStructure : Detect a coherent interval around the peak m=2 amplitude.

    Notes
    -----
    An explicit ``region`` gives ``selection="fixed"`` and bypasses the search.
    Here ``detected=True`` means the chosen harmonic is measurable in that
    window. It does not establish that the disc hosts a bar. The supplied
    interval [inner, outer) selects particles by cylindrical radius. Use the
    returned R0, Rm and R1 to reproduce the weighting. Interior edges lie
    halfway between adjacent squared radii in R², so the effective window
    may differ from the requested bounds.

    Automatic selection follows patternSpeed 0.6.3. Score overlapping
    windows by the norm of even amplitudes minus the norm of odd amplitudes,
    then grow around the peak while checking m=2 orientation and strength.
    Both search methods measure the final mode on individual particles.

    For ``q = (R^2 - Rm^2) / (Redge^2 - Rm^2)``, choose the edge on the
    particle's side of the centre. Use ``W = 2 (1 - q)^2 (1 + 2 q)`` and
    ``Z = sum(M W exp(i m phi))``. The orientation is ``arg(Z) / m``
    modulo ``2 pi / m``. The rate ``Im((dZ/dt) / Z) / m`` includes both
    ``dW/dt`` from radial motion and the angular derivative. Rotation from
    +x to +y is positive.

    Propagate the full moment covariance at fixed window [1]_. Sampling
    errors exclude region selection, centring and frame uncertainty.
    The optional ``moments["sample_id"]`` identifies the ordered planar
    sample used for the calculation. Keep the snapshot and selection
    provenance separately.

    On failure ``detected=False`` and the angle, rate and their errors are
    NaN. Fixed-window reasons are ``too_few_particles`` (fewer than two
    selected), ``degenerate_window`` (Rm outside the open effective interval)
    and ``weak_signal`` (zero total weight or relative amplitude at most
    1e-12). Automatic selection can also report ``no_search_window``,
    ``weak_peak`` or ``short_region`` and applies its own population cuts.

    References
    ----------
    .. [1] Dehnen, Semczuk & Schönrich (2023), MNRAS 518, 2712, Appendix A.
       https://arxiv.org/abs/2211.00674

    Examples
    --------
    For a prepared stellar sample ``sim``, impose a window in kpc.

    >>> from pynbodyext.properties import DehnenBar
    >>> result = DehnenBar(region=(0, 4, 2)).run(sim).value
    >>> speed = result.pattern_speed if result.detected else None
    >>> result.selection
    'fixed'
    """

    signature_name = "pynbodyext.properties.DehnenBar"
    mode: int = Param.static(default=2, kw_only=True)
    region: tuple[float, ...] | None = Param.static(default=None, kw_only=True)
    analysis: str = Param.static(default="fft", kw_only=True)
    diagnostics: bool = Param.static(default=False, kw_only=True)
    max_mode: int = Param.static(default=6, kw_only=True)
    min_bin_particles: int = Param.static(default=4000, kw_only=True)
    max_bin_particles: int = Param.static(default=32000, kw_only=True)
    max_bin_dex: float = Param.static(default=0.05, kw_only=True)
    overlap_depth: int = Param.static(default=3, kw_only=True)
    max_radius_median: float | None = Param.static(default=2.4, kw_only=True)
    min_peak_strength: float = Param.static(default=0.1, kw_only=True)
    min_strength: float = Param.static(default=0.025, kw_only=True)
    phase_tolerance_deg: float = Param.static(default=10.0, kw_only=True)
    min_bar_dex: float = Param.static(default=0.2, kw_only=True)
    min_bar_particles: int = Param.static(default=50000, kw_only=True)

    def __post_init__(self) -> None:
        if self.analysis not in ("fft", "direct") or not isinstance(self.diagnostics, bool):
            raise ValueError("Select analysis='fft' or 'direct' and boolean diagnostics.")
        check_integer(self.mode, "mode")
        check_integer(self.max_mode, "max_mode", 2)
        check_integer(self.min_bin_particles, "min_bin_particles", 101)
        check_integer(self.max_bin_particles, "max_bin_particles", self.min_bin_particles)
        check_integer(self.min_bar_particles, "min_bar_particles", 1000)
        check_integer(self.overlap_depth, "overlap_depth", 0)
        if self.overlap_depth >= int(self.min_bin_particles).bit_length():
            raise ValueError("overlap_depth would create repeated particle rank intervals.")
        values = (
            self.min_peak_strength,
            self.min_strength,
            self.phase_tolerance_deg,
            self.min_bar_dex,
            self.max_bin_dex,
        )
        if not all(_real_scalar(v) and np.isfinite(v) for v in values):
            raise ValueError("Bar detection thresholds must be finite.")
        if not 0 <= self.min_strength < self.min_peak_strength <= 0.4:
            raise ValueError("Require 0 <= min_strength < min_peak_strength <= 0.4.")
        if not 2 <= self.phase_tolerance_deg <= 20:
            raise ValueError("phase_tolerance_deg must lie in [2, 20].")
        if not 0 < self.max_bin_dex <= 0.2 or self.min_bar_dex < 0:
            raise ValueError("Require 0 < max_bin_dex <= 0.2 and nonnegative min_bar_dex.")
        if self.max_radius_median is not None and (
            not _real_scalar(self.max_radius_median) or not 0 < self.max_radius_median < np.inf
        ):
            raise ValueError("max_radius_median must be positive and finite or None.")
        if self.region is not None:
            if (
                not isinstance(self.region, (list, tuple))
                or len(self.region) not in (2, 3)
                or not all(_real_scalar(v) and np.isfinite(v) for v in self.region)
            ):
                raise ValueError("region must be (inner, outer[, centre]) in kpc.")
            self.region = tuple(map(float, self.region))
            record_init_value(self, "region", self.region)
            a, b = self.region[:2]
            if not 0 <= a < b or len(self.region) == 3 and not a < self.region[2] < b:
                raise ValueError("Require 0 <= inner < outer and an interior window centre.")

    def calculate(self, sim: SimSnap, params: Any = None) -> DehnenResult:
        """Measure a smooth-window harmonic's angle and rotation rate with radial flux and sampling errors."""
        sample = _Sample.read(sim)
        result = DehnenResult(
            detected=False,
            reason="too_few_particles",
            method="dehnen",
            version="0.6.3",
            selection=self.analysis if self.region is None else "fixed",
            mode=self.mode,
            count=0,
            R0=SimArray(np.nan, "kpc"),
            Rm=SimArray(np.nan, "kpc"),
            R1=SimArray(np.nan, "kpc"),
            angle=SimArray(np.nan, "rad"),
            angle_error=SimArray(np.nan, "rad"),
            pattern_speed=SimArray(np.nan, _RATE),
            pattern_speed_error=SimArray(np.nan, _RATE),
            angle_speed_correlation=np.nan,
        )
        if self.region is not None:
            region = _fixed_region(sample, self.region)
        elif len(sample.r2) < self.min_bin_particles:
            return result
        else:
            table = analyse_disc(sample, self)
            region = find_region(table, self)
            if self.diagnostics:
                result["disc"] = table
        if "reason" in region:
            result.update(region)
            return result
        result.update({k: region[k] for k in ("R0", "Rm", "R1")}, count=region["stop"] - region["start"])
        moments = window_moments(sample, region, self.mode)
        if "reason" in moments:
            result.update(moments)
            return result
        if self.diagnostics:
            result["moments"] = moments
        values = propagate_errors(moments)
        result.update(values, detected="reason" not in values, reason=values.get("reason"))
        return result
