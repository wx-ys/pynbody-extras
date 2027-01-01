"""Frequency maps, low-order commensurabilities and finite-window changes for orbit ensembles."""

from collections.abc import Mapping
from functools import lru_cache
from itertools import product
from math import gcd, isclose, remainder, tau
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels._orbit_families import candidates
from pynbodyext.kernels._orbit_units import FREQUENCY, KPC_PER_MYR, SPEED, TIME, physical, vectors
from pynbodyext.kernels._orbits import rotate, rotating_frame
from pynbodyext.kernels.frequencies import _cylindrical_lines, _lines, _options
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["FrequencyMap", "frequency_map"]


class FrequencyMap(Measurement):
    """Cartesian orbital lines, frequency ratios, resonances and split-window diagnostics.

    Attributes
    ----------
    omega, omega_first, omega_last : SimArray
        Leading positive Cartesian frequencies (N, 3) in km/s/kpc for the whole
        series and its two disjoint ends. An unresolved axis contains NaN.
    lines, amplitudes : SimArray
        Extracted frequencies in km/s/kpc and corresponding amplitudes in kpc
        in extraction order, shape (N, 3, n_terms).
    lines_first, lines_last, amplitudes_first, amplitudes_last : SimArray
        Same spectral information for each disjoint half.
    possible_line_switch : ndarray
        Boolean (N, 3) indicating reciprocal matches to weaker lines within
        one frequency bin when the leading peaks differ by more than one bin.
        Always false with n_terms=1.
    ratios : ndarray
        Map coordinates (Omega_x/Omega_z, Omega_y/Omega_z), shape (N, 2).
    diffusion, diffusion_by_axis : ndarray
        Maximum fractional drift across resolved axes (N,) and individual
        absolute fractional changes (N, 3). NaN when unavailable.
    resonances, detuning : tuple
        Per orbit, primitive integer relations (K, 3) and normalized absolute
        detuning (K,) sorted by increasing order then mismatch.
    frame, pattern_speed, phase : str and SimArray
        Measurement axes, field speed in km/s/kpc and angle at time zero in radians.
    bar_angle : SimArray
        Diagnostic x axis relative to the fitted field in radians.
    sample_interval, sample_count, window_samples, n_terms : SimArray and int
        Signed cadence in Myr, sample count, length of each half and number of requested lines.
    max_relative_error, conservation_ok : ndarray, optional
        Per-orbit invariant drift and finite threshold test if diagnostics
        were supplied. Excluded orbits keep their measured lines.
    potential_quality, in_sample_bounds : dict and ndarray, optional
        Adaptive field decision and coarse per-orbit coverage of integration checks.
        A failed fit or a checked position outside the tested envelope withholds
        the family label while retaining spectral diagnostics.
    family, circulation_axis : ndarray, optional
        Candidate family and tube axis per orbit. Empty axis for other families.
    omega_R, omega_phi : SimArray, optional
        Leading lines of cylindrical radius and complex x + i y in km/s/kpc.
    cylindrical_ratios : ndarray, optional
        Map coordinates (Omega_phi/Omega_R, Omega_z/Omega_R) in the analysis
        frame, shape (N, 2). Missing radial lines yield two NaNs.
    circulation, axis_ratio, major_axis_angle : array, optional
        Signed angular momentum fraction per axis, projected minor-to-major
        RMS ratio and major axis orientation from x in radians.

    See Also
    --------
    frequency_map : Construct the map from trajectories.
    naff : Inspect individual signals and their residuals.

    Notes
    -----
    Leading lines can be harmonics or combinations of the independent frequencies.
    Finite-window changes include estimation noise, line changes and numerical
    error. Interpret family evidence separately.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import frequency_map
    >>> t = np.arange(1024)
    >>> f = frequency_map({"time": t, "position": np.cos(t[:, None] * [0.1, 0.2, 0.3])})
    >>> np.testing.assert_allclose(f.ratios, [[1 / 3, 2 / 3]])
    """

    if TYPE_CHECKING:
        potential_quality: dict[str, Any]
        in_sample_bounds: np.ndarray
        omega: SimArray
        omega_first: SimArray
        omega_last: SimArray
        lines: SimArray
        lines_first: SimArray
        lines_last: SimArray
        amplitudes: SimArray
        amplitudes_first: SimArray
        amplitudes_last: SimArray
        possible_line_switch: np.ndarray
        ratios: np.ndarray
        diffusion: np.ndarray
        diffusion_by_axis: np.ndarray
        resonances: tuple[np.ndarray, ...]
        detuning: tuple[np.ndarray, ...]
        pattern_speed: SimArray
        phase: SimArray
        bar_angle: SimArray
        frame: str
        sample_interval: SimArray
        sample_count: int
        window_samples: int
        n_terms: int
        window_order: int
        min_cycles: float
        max_order: int
        tolerance: float
        max_drift: float
        max_relative_error: np.ndarray
        conservation_ok: np.ndarray
        family: np.ndarray
        circulation: np.ndarray
        circulation_axis: np.ndarray
        axis_ratio: np.ndarray
        major_axis_angle: SimArray
        omega_R: SimArray
        omega_phi: SimArray
        cylindrical_ratios: np.ndarray

    def compare(self, other: "FrequencyMap", *, axes: str = "xyz", tolerance: float = 0.01) -> dict[str, np.ndarray]:
        """Compare full-window lines to a repeated measurement in the same frame.

        Parameters
        ----------
        other : FrequencyMap
            Repeat with the same tracer order and coordinate axes. Particle
            identities are the caller's responsibility. Sampling can differ.
        axes : str, default "xyz"
            Distinct Cartesian axes to require. Use "xy" for planar orbits.
        tolerance : float, default 0.01
            Maximum allowed fractional change on every requested axis.

        Returns
        -------
        dict
            relative_change and possible_line_switch cover all three axes.
            max_relative_change and agree use the requested axes. Missing
            lines on these axes give NaN and False. If both maps have family
            labels, family retains only matching labels with agreeing lines
            and no suspected exchange on the selected axes.

        Notes
        -----
        The denominator is the leading frequency in this map. A reciprocal
        exchange uses the wider of the two bin widths and requires at least
        two extracted lines in both measurements. It leaves the raw change
        and numerical agreement test untouched.
        """
        if not isinstance(other, FrequencyMap):
            raise TypeError("Compare with another FrequencyMap.")
        if not isinstance(axes, str) or not axes or set(axes) - set("xyz") or len(set(axes)) != len(axes):
            raise ValueError("Use distinct Cartesian axes from xyz.")
        limit = scalar_in_units(tolerance, None, "tolerance")
        if limit < 0:
            raise ValueError("tolerance must be nonnegative.")
        if not _same_frame(self, other):
            raise ValueError("Compare maps measured in the same reference frame.")
        first, last = (np.asarray(m.lines.in_units(FREQUENCY)) for m in (self, other))
        if first.shape[0] != last.shape[0]:
            raise ValueError("Compare the same orbits in the same order.")
        width = max(
            2
            * np.pi
            / (m.sample_count * abs(scalar_in_units(m.sample_interval, TIME, "sample_interval")) * KPC_PER_MYR)
            for m in (self, other)
        )
        switched = _line_switch(first, last, width)
        change = np.abs(last[..., 0] / first[..., 0] - 1)
        selected = ["xyz".index(axis) for axis in axes]
        maximum = change[:, selected].max(axis=1)
        agree = maximum <= limit
        result = {
            "relative_change": change,
            "max_relative_change": maximum,
            "agree": agree,
            "possible_line_switch": switched,
        }
        if "family" in self and "family" in other:
            keep = agree & ~switched[:, selected].any(axis=1) & (self.family == other.family)
            result["family"] = np.where(keep, self.family, "unclassified")
        return result

    def relation_stability(
        self, relation: Any, *repeats: "FrequencyMap", tolerance: float | None = None
    ) -> dict[str, np.ndarray]:
        """Measure one integer relation across full windows, half windows and repeats.

        Parameters
        ----------
        relation : sequence of three integers
            Cartesian coefficients with both signs, such as (1, -2, 0).
        *repeats : FrequencyMap
            Additional fields, step sizes or durations in the same frame and
            tracer order. The caller is responsible for matching the initial states.
        tolerance : float, optional
            Maximum normalized detuning in every window. Defaults to this map's
            tolerance. A missing required line makes the range unresolved.

        Returns
        -------
        dict
            Absolute detuning and signed_detuning (maps, 3, orbits) for the
            full, first and last windows. Divide the signed sum of the
            frequency terms by the sum of their absolute values.
            Per-orbit extrema, line-switch, resolution and stability flags.
            A stable candidate also requires spatial coverage, fit and invariant checks
            when supplied. This test does not establish trapping or chaos.
        """
        coeff = np.asarray(relation)
        if (
            coeff.shape != (3,)
            or coeff.dtype.kind not in "iu"
            or np.ma.is_masked(relation)
            or not coeff.min() < 0 < coeff.max()
        ):
            raise ValueError("Give a signed three-integer frequency relation with both signs.")
        limit = self.tolerance if tolerance is None else scalar_in_units(tolerance, None, "tolerance")
        if not 0 <= limit < 1:
            raise ValueError("Use a relative tolerance in [0,1).")
        keep = coeff != 0
        detuning = []
        switch = np.zeros(len(self.omega), dtype=bool)
        eligible = np.ones_like(switch)
        for measurement in (self, *repeats):
            if measurement is not self:
                comparison = self.compare(measurement)
                switch |= comparison["possible_line_switch"][:, keep].any(axis=1)
            switch |= measurement.possible_line_switch[:, keep].any(axis=1)
            if "conservation_ok" in measurement:
                eligible &= measurement.conservation_ok
            if "potential_quality" in measurement:
                eligible &= measurement["potential_quality"]["passed"]
                eligible &= measurement["in_sample_bounds"]
            windows = np.stack(
                [
                    np.asarray(measurement[name].in_units(FREQUENCY))[:, keep]
                    for name in ("omega", "omega_first", "omega_last")
                ]
            )
            terms = windows * coeff[keep]
            scale = np.sum(np.abs(terms), axis=2)
            detuning.append(np.divide(np.sum(terms, axis=2), scale, where=scale > 0, out=np.full_like(scale, np.nan)))
        signed = np.stack(detuning)
        values = np.abs(signed)
        maximum = values.max(axis=(0, 1))
        return {
            "detuning": values,
            "signed_detuning": signed,
            "min_detuning": values.min(axis=(0, 1)),
            "max_detuning": maximum,
            "resolved": np.isfinite(maximum),
            "possible_line_switch": switch,
            "quality_ok": eligible,
            "stable": (maximum <= limit) & ~switch & eligible,
        }

    def plot(self, ax: Any = None, *, plane: str = "ratios", **options: Any) -> Any:
        """Plot a frequency map, colouring by log10 Cartesian drift unless c or color is supplied.

        The default shows x/z and y/z. Use plane="cylindrical" for signed
        azimuthal and vertical lines relative to the radial line. Use
        plane="xy", "xz" or "yz" to show two angular frequencies in
        km/s/kpc even when the third axis is unresolved. Pass an existing
        axes or omit ax to create one. Other options go to scatter. Return
        its collection for a colour bar or further styling.
        """
        if plane == "ratios":
            x, y = np.asarray(self["ratios"]).T
            labels = (r"$\Omega_x/\Omega_z$", r"$\Omega_y/\Omega_z$")
        elif plane == "cylindrical":
            if "cylindrical_ratios" not in self:
                raise ValueError("Measure the map with cylindrical=True or classify=True first.")
            x, y = np.asarray(self["cylindrical_ratios"]).T
            labels = (r"$\Omega_\phi/\Omega_R$", r"$\Omega_z/\Omega_R$")
        elif plane in ("xy", "xz", "yz"):
            omega = self["omega"].in_units(FREQUENCY)
            x, y = (np.asarray(omega)[:, "xyz".index(axis)] for axis in plane)
            labels = (rf"$\Omega_{plane[0]}$ (km/s/kpc)", rf"$\Omega_{plane[1]}$ (km/s/kpc)")
        else:
            raise ValueError("plane must be ratios, cylindrical, xy, xz or yz.")
        if ax is None:
            from matplotlib import pyplot as plt

            _, ax = plt.subplots()
        if "c" not in options and "color" not in options:
            with np.errstate(divide="ignore", invalid="ignore"):
                options["c"] = np.log10(np.maximum(self["diffusion"], np.finfo(float).eps))
            options.setdefault("plotnonfinite", True)
        ax.set(xlabel=labels[0], ylabel=labels[1])
        return ax.scatter(x, y, **options)


def _same_frame(left: FrequencyMap, right: FrequencyMap) -> bool:
    if left.frame != right.frame:
        return False
    frames = {m["potential_quality"]["frame"] for m in (left, right) if "frame" in m.get("potential_quality", {})}
    if len(frames) > 1:
        return False
    if left.frame == "inertial":
        return True
    speeds = [scalar_in_units(m.pattern_speed, FREQUENCY, "pattern_speed") for m in (left, right)]
    angles = [
        scalar_in_units(m.phase, "rad", "phase") + scalar_in_units(m.bar_angle, "rad", "bar_angle")
        for m in (left, right)
    ]
    # Conversion from degrees can round a full turn by a few nanoradians.
    return isclose(speeds[0], speeds[1], rel_tol=1e-12) and abs(remainder(angles[1] - angles[0], tau)) <= 1e-8


def _line_switch(left: np.ndarray, right: np.ndarray, width: float) -> np.ndarray:
    """Require both leading peaks to recur in the other set of secondary lines."""
    return (
        (np.abs(left[..., 0] - right[..., 0]) > width)
        & np.any(np.abs(left[..., 1:] - right[..., :1]) <= width, axis=-1)
        & np.any(np.abs(right[..., 1:] - left[..., :1]) <= width, axis=-1)
    )


@lru_cache(maxsize=12)
def _relations(order: int) -> np.ndarray:
    """Primitive signed triples with the first nonzero coefficient positive."""
    grid = range(-order, order + 1)
    return np.asarray(
        [
            k
            for k in product(range(order + 1), grid, grid)
            if sum(map(abs, k)) <= order and min(k) < 0 < max(k) and (k[0] > 0 or k[1] > 0) and gcd(*k) == 1
        ],
        dtype=int,
    ).reshape(-1, 3)


def meridional_resonance(omega: np.ndarray, order: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Return the closest primitive radial and vertical commensurability for each action torus."""
    relations = _relations(order)
    pairs = relations[relations[:, 1] == 0][:, (0, 2)]
    radial = omega[:, :1] * pairs[:, 0]
    vertical = omega[:, 2:] * pairs[:, 1]
    scale = np.abs(radial) + np.abs(vertical)
    residual = np.divide(np.abs(radial + vertical), scale, out=np.full_like(scale, np.inf), where=scale > 0)
    index = residual.argmin(axis=1)
    best = residual[np.arange(len(index)), index]
    valid = np.isfinite(best)
    return np.where(valid[:, None], pairs[index], 0), np.where(valid, best, np.nan)


def _resonances(omega: np.ndarray, max_order: int, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    indices = _relations(max_order)
    eligible = indices[(indices[:, ~np.isfinite(omega)] == 0).all(axis=1)]
    terms = eligible * np.nan_to_num(omega)
    error = np.abs(terms.sum(axis=1)) / np.abs(terms).sum(axis=1)
    rows = np.flatnonzero(error <= tolerance)
    order = np.abs(eligible[rows]).sum(axis=1)
    rows = rows[np.lexsort((error[rows], order))]
    return eligible[rows], error[rows]


def track_quality(track: Mapping[str, Any], count: int) -> dict[str, Any]:
    """Copy a track's force decision and its full integration coverage together."""
    if "potential_quality" not in track and "in_sample_bounds" not in track:
        return {}
    check = track.get("potential_quality")
    coverage = np.asarray(track.get("in_sample_bounds"))
    if (
        not isinstance(check, Mapping)
        or not isinstance(check.get("passed"), bool)
        or coverage.shape != (count,)
        or coverage.dtype.kind != "b"
    ):
        raise ValueError("Expected a potential quality decision and one sample flag per orbit.")
    return {"potential_quality": dict(check), "in_sample_bounds": coverage.copy()}


def orbit_samples(
    track: Mapping[str, Any], frame: str, classify: bool, bar_angle: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str, float, float]:
    """Read uniformly sampled physical positions and optional velocities in the requested chart."""
    t = physical(track["time"], TIME, "time")
    x = vectors(track["position"], "kpc", "position")
    if x.ndim == 2:
        x = x[:, None, :]
    if t.ndim != 1 or len(t) < 32 or x.ndim != 3 or x.shape[0] != len(t) or not x.shape[1]:
        raise ValueError("Use at least 32 times (T,) and positions (T, 3) or (T, N, 3).")
    step = (t[-1] - t[0]) / (len(t) - 1)
    if step == 0 or not np.allclose(np.diff(t), step, rtol=1e-8, atol=0):
        raise ValueError("Use uniform, strictly monotone output times.")
    omega = scalar_in_units(track.get("pattern_speed", 0.0), FREQUENCY, "pattern_speed")
    phase = scalar_in_units(track.get("phase", 0.0), "rad", "phase")
    if frame == "auto":
        frame = "rotating" if omega or phase or bar_angle else "inertial"
    v = None
    if classify:
        if "velocity" not in track:
            raise ValueError("Supply velocity to classify orbits.")
        v = vectors(track["velocity"], SPEED, "velocity")
        if v.ndim == 2:
            v = v[:, None, :]
        if v.shape != x.shape:
            raise ValueError("velocity and position must have matching shapes.")
    if frame == "rotating":
        orientation = phase + bar_angle
        if v is None:
            x = rotate(x, -(omega * KPC_PER_MYR * t[:, None] + orientation))
        else:
            q, relative = rotating_frame(x, v, t, omega, orientation)
            x, v = np.asarray(q), np.asarray(relative)
    elif frame != "inertial":
        raise ValueError("frame must be auto, rotating or inertial.")
    elif bar_angle:
        raise ValueError("bar_angle applies only to rotating axes.")
    return t, x, v, frame, omega, phase


def _cartesian(x: np.ndarray, dt: float, count: int, order: int, minimum: float) -> dict[str, Any]:
    half = len(x) // 2
    peaks = np.full((3, x.shape[1], 3, count), np.nan)
    amplitudes = np.full_like(peaks, np.nan)
    factor = 2 * np.pi / (abs(dt) * KPC_PER_MYR)
    for i, orbit in enumerate(x.transpose(1, 0, 2)):
        noise = 64 * np.finfo(float).eps * np.max(np.abs(orbit))
        for j, series in enumerate(orbit.T):
            if np.ptp(series) <= noise:
                continue
            for k, window in enumerate((series, series[:half], series[-half:])):
                freq, c, _, _ = _lines(window, count, order, minimum)
                peaks[k, i, j] = freq * factor
                amplitudes[k, i, j] = np.abs(c)
    omega, first, last = peaks[..., 0]
    by_axis = np.abs(last - first) / first
    by_axis[~np.isfinite(omega)] = np.nan
    switched = _line_switch(peaks[1], peaks[2], factor / half)
    return {
        "omega": SimArray(omega, FREQUENCY),
        "omega_first": SimArray(first, FREQUENCY),
        "omega_last": SimArray(last, FREQUENCY),
        "lines": SimArray(peaks[0], FREQUENCY),
        "lines_first": SimArray(peaks[1], FREQUENCY),
        "lines_last": SimArray(peaks[2], FREQUENCY),
        "amplitudes": SimArray(amplitudes[0], "kpc"),
        "amplitudes_first": SimArray(amplitudes[1], "kpc"),
        "amplitudes_last": SimArray(amplitudes[2], "kpc"),
        "possible_line_switch": switched,
        "ratios": omega[:, :2] / omega[:, 2:3],
        "diffusion_by_axis": by_axis,
        "diffusion": np.fmax.reduce(by_axis, axis=1),
        "window_samples": half,
    }


def frequency_map(
    track: Mapping[str, Any],
    *,
    frame: str = "auto",
    bar_angle: Any = 0.0,
    n_terms: int = 1,
    window_order: int = 2,
    min_cycles: float = 3.0,
    max_order: int = 6,
    tolerance: float = 0.005,
    cylindrical: bool = False,
    classify: bool = False,
    max_drift: float = 0.001,
) -> FrequencyMap:
    """Measure dominant Cartesian orbital frequencies, commensurabilities and drift.

    Parameters
    ----------
    track : OrbitTrack or mapping
        Inertial position (T, N, 3) or (T, 3) in kpc and uniform time (T,) in Myr.
        At least 32 samples. Optional pattern_speed in km/s/kpc and phase in radians.
    frame : {"auto", "rotating", "inertial"}, default "auto"
        Use the field axes if rotation or phase is specified, otherwise inertial axes.
    bar_angle : angle, default 0
        Angle of the bar relative to x in the fitted field, in radians. Align
        the diagnostic axes with this direction in the rotating frame. A
        nonzero value selects that frame automatically.
    n_terms : int, default 1
        Number of NAFF lines to seek for each coordinate in every window.
    window_order : int, default 2
        Hann power from 0 to 8.
    min_cycles : float, default 3
        Minimum absolute frequency in bins per window, at least one.
    max_order : int, default 6
        Maximum sum of absolute integer coefficients, from 2 to 12.
    tolerance : float, default 0.005
        Maximum normalized detuning, in [0, 1).
    cylindrical : bool, default False
        Measure the positive radial line and the signed line of x + i y
        in the chosen frame. Requires only positions. Implied by classify.
    classify : bool, default False
        Also use inertial velocity in km/s for box, tube or x1-related
        candidates. For the last label the rotating x axis must follow the bar.
    max_drift : float, default 0.001
        Largest tolerated maximum relative invariant error for classification.
        A measured track without error diagnostics only uses kinematic checks.

    Returns
    -------
    FrequencyMap
        Angular frequencies, ratios, candidate integer relations and fractional
        changes in input row order. Unresolved lines and ratios are NaN.

    See Also
    --------
    integrate_orbit : Produce a uniformly sampled track.
    naff : Inspect one time series for weaker or signed lines.

    Notes
    -----
    For each primitive k compute abs(k dot omega) / sum(abs(k_i omega_i))
    using only resolved axes. Compare disjoint equal windows, dropping the
    middle sample for odd T. Diffusion is the largest absolute change relative
    to the first frequency among axes resolved in all three windows. Peaks
    can exchange rank. With n_terms > 1 a possible reciprocal exchange
    withholds the family label without modifying the drift. A small
    detuning alone does not establish trapping.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import frequency_map
    >>> t = np.arange(2048)
    >>> data = frequency_map({"time": t, "position": np.cos(t[:, None] * [0.1, 0.2, 0.3])})
    >>> assert [2, -1, 0] in data.resonances[0].tolist()
    """
    options = _options(n_terms, window_order, min_cycles)
    limit = as_integer(max_order, "max_order", 2)
    tolerance = scalar_in_units(tolerance, None, "tolerance")
    if limit > 12 or not 0 <= tolerance < 1:
        raise ValueError("Use max_order <= 12 and 0 <= tolerance < 1.")
    if not isinstance(classify, bool) or not isinstance(cylindrical, bool):
        raise ValueError("classify and cylindrical must be boolean.")
    max_drift = scalar_in_units(max_drift, None, "max_drift")
    if max_drift < 0:
        raise ValueError("max_drift must be nonnegative.")
    offset = scalar_in_units(bar_angle, "rad", "bar_angle")
    t, x, velocity, frame, speed, phase = orbit_samples(track, frame, classify, offset)
    if 3 * options[0] >= len(t) // 2:
        raise ValueError("Require more than three samples per line in each half.")
    dt = (t[-1] - t[0]) / (len(t) - 1)
    result = _cartesian(x, dt, *options)
    if cylindrical or velocity is not None:
        radial, azimuthal = _cylindrical_lines(x, dt, options)
        vertical = np.asarray(result["omega"])[:, 2]
        result.update(
            omega_R=SimArray(radial, FREQUENCY),
            omega_phi=SimArray(azimuthal, FREQUENCY),
            cylindrical_ratios=np.column_stack((azimuthal, vertical)) / radial[:, None],
        )
        if velocity is not None:
            result.update(
                candidates(
                    x,
                    velocity,
                    speed if frame == "rotating" else 0.0,
                    radial,
                    azimuthal,
                    np.asarray(result["omega"]),
                    result["diffusion_by_axis"],
                )
            )
    ambiguous = result["possible_line_switch"].any(axis=1)
    if "max_relative_error" in track:
        drift = np.asarray(track["max_relative_error"])
        if drift.shape != (x.shape[1],) or drift.dtype.kind not in "iuf" or np.any(drift < 0):
            raise ValueError("Supply one nonnegative max_relative_error or NaN per orbit.")
        good = np.isfinite(drift) & (drift <= max_drift)
        result.update(max_relative_error=drift.copy(), conservation_ok=good)
        ambiguous |= ~good
    quality = track_quality(track, x.shape[1])
    if quality:
        result.update(quality)
        ambiguous |= ~quality["in_sample_bounds"]
        if not quality["potential_quality"]["passed"]:
            ambiguous[:] = True
    if classify:
        result["family"][ambiguous] = "unclassified"
        result["circulation_axis"][ambiguous] = ""
    matches = [_resonances(row, limit, tolerance) for row in np.asarray(result["omega"])]
    resonances, detuning = zip(*matches, strict=True)
    return FrequencyMap(
        **result,
        frame=frame,
        pattern_speed=SimArray(speed, FREQUENCY),
        phase=SimArray(phase, "rad"),
        bar_angle=SimArray(offset, "rad"),
        resonances=resonances,
        detuning=detuning,
        sample_interval=SimArray(dt, TIME),
        sample_count=len(t),
        n_terms=options[0],
        window_order=options[1],
        min_cycles=options[2],
        max_order=limit,
        tolerance=tolerance,
        max_drift=max_drift,
    )
