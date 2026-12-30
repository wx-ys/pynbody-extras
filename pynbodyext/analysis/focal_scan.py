"""Evaluate the stability of the focal-length choice on a separate part of each orbit."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.action_fit import orbit_drift
from pynbodyext.analysis.actions import orbital_actions
from pynbodyext.analysis.frequencies import orbit_samples, track_quality
from pynbodyext.analysis.orbital_frame import symmetry
from pynbodyext.analysis.orbits import OrbitTrack
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.orbit_units import ENERGY, FREQUENCY, MOMENTUM, physical
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["FocalScan", "scan_focal_lengths"]

_REASONS = ("ok", "inconsistent_track", "insufficient_excursion", "no_training_candidate", "incomplete_validation")


class FocalScan(Measurement):
    """Action stability across focal lengths and two disjoint time windows.

    Attributes
    ----------
    candidates : SimArray
        Lengths in kpc. Index zero (NaN) is the automatic prescription.
    coverage, scatter : ndarray
        Orbit by candidate by window (training then validation). Fractions
        accepted and normalized joint radial and vertical action scatter.
    mean_actions : SimArray
        Same leading axes with a trailing radial, azimuthal and vertical
        component in kpc km/s. Computed over accepted samples only.
    mean_frequencies : SimArray
        Signed mean rates in km/s/kpc on each coordinate's own support.
    frequency_coverage, frequency_scatter : ndarray
        Orbit by candidate by window by coordinate. Accepted fraction
        and standard deviation divided by the absolute mean frequency.
        Scatter requires at least two values and a nonzero mean.
    choice, valid, reason : ndarray
        Training winner (-1 if none), usable comparison and status code
        indexing reasons. Validation can veto a choice but never replace it.
    potential_quality, in_sample_bounds : dict, ndarray, optional
        Integration decision and coverage. The supplied scan field has
        separate scan_potential_quality and scan_in_sample_bounds evaluated
        over all saved positions, including those skipped in the scan.
    excursions : ndarray
        Per orbit and window, counts of inward-to-outward radial turns and
        upward plane crossings on the original output cadence.
    scale : SimArray
        Training RMS spherical radius times RMS total speed in kpc km/s.

    See Also
    --------
    scan_focal_lengths : Compare a local prescription with fixed focal lengths.
    ActionAngles : Inspect the individual phase points.

    Notes
    -----
    The choice uses only first-window actions. Frequencies have separate
    diagnostics and do not affect selection. Compare validation scatter at
    similar coverage. A low variance alone cannot establish an unbiased
    action or distinguish trapped and circulating orbits.

    Examples
    --------
    Given a scan result s,

    >>> assert s.scatter.shape[2] == 2
    """

    if TYPE_CHECKING:
        candidates: SimArray
        coverage: np.ndarray
        scatter: np.ndarray
        mean_frequencies: SimArray
        frequency_coverage: np.ndarray
        frequency_scatter: np.ndarray
        choice: np.ndarray
        valid: np.ndarray


def _excursions(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Count two phase landmarks on the full saved track in each window."""
    vr = np.sum(p[..., :2] * v[..., :2], axis=-1)
    markers = np.stack((vr, p[..., 2]), axis=-1)
    return np.stack([((m[:-1] < 0) & (m[1:] >= 0)).sum(0) for m in np.array_split(markers, 2)], axis=1)


def _moments(data: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the same divisor across all candidates, even when acceptance differs."""
    usable = np.isfinite(data).all(axis=-1)
    count = usable.sum(axis=0)
    denom = np.where(count > 0, count, np.nan)
    mean = np.where(usable[..., None], data, 0.0).sum(axis=0) / denom[:, None]
    squared = np.sum((data[..., ::2] - mean[None, :, ::2]) ** 2, axis=-1)
    joint = np.sqrt(np.where(usable, squared, 0.0).sum(axis=0) / denom)
    return count / len(data), joint / scale, mean


def _frequency_moments(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure each derivative on its own support, independently of the action selection."""
    usable = np.isfinite(data)
    count = usable.sum(axis=0)
    mean = np.where(usable, data, 0.0).sum(axis=0) / np.where(count > 0, count, np.nan)
    residual = np.where(usable, data - mean, 0.0)
    variance = (residual**2).sum(axis=0) / np.where(count > 1, count, np.nan)
    return count / len(data), np.sqrt(variance) / np.where(mean != 0, np.abs(mean), np.nan), mean


def _training_choice(coverage: np.ndarray, scatter: np.ndarray, minimum: float) -> tuple[np.ndarray, np.ndarray]:
    """Select with the training slice alone. Retain its failures even if other lengths validate."""
    ok = (coverage[:, :, 0] >= minimum) & np.isfinite(scatter[:, :, 0])
    best = np.where(ok, scatter[:, :, 0], np.inf).argmin(axis=1)
    test = coverage[np.arange(len(best)), best, 1] >= minimum
    best[~ok.any(axis=1)] = -1
    return best, test


def scan_focal_lengths(
    model: PotentialModel,
    track: OrbitTrack,
    focal_lengths: Any,
    *,
    samples: int = 64,
    min_coverage: float = 1.0,
    max_drift: float = 1e-4,
    order: int = 64,
    rtol: float = 1e-6,
    max_defect: float = 0.1,
) -> FocalScan:
    """Check local separation against fixed focal lengths on held-out orbit samples.

    Parameters
    ----------
    model : PotentialModel
        The static, reflection-symmetric, flattened field used to generate
        the track, already aligned about z.
    track : OrbitTrack
        Uniformly sampled in the same coordinates as the field.
    focal_lengths : array-like
        Increasing positive candidates in kpc. The automatic rule is
        always included first.
    samples : int, default 64
        Up to this many points, divided equally between the first and
        second halves. Use an even number of at least 32.
    min_coverage : float, default 1
        Minimum accepted fraction per window, in (0.5, 1].
    max_drift : float, default 1e-4
        Maximum normalized energy drift, angular momentum drift and
        disagreement with recorded specific energy.
    order, rtol, max_defect : optional
        Same quadrature and separation limits as orbital_actions.

    Returns
    -------
    FocalScan
        Mean actions and frequencies with their own coverage and scatter,
        a training choice and separate validation status for each orbit.

    See Also
    --------
    orbital_actions : Repeat a measurement with a chosen focal_length.
    fit_orbit_actions : Fit a generating function to the full track.

    Notes
    -----
    Minimize the square root of the sum of radial and vertical variances
    over accepted samples. Use one normalization from the training window.
    Each half should contain both a radial minimum and an upward plane
    crossing. These are minimum coverage checks. Inspect phase sampling
    and vary cadence, duration and the grid. Lowering min_coverage may
    favour candidates that drop difficult phases.

    References
    ----------
    Sanders & Binney (2016), MNRAS 457, 2107.

    Examples
    --------
    >>> from pynbodyext.properties import isochrone_potential, scan_focal_lengths
    >>> m = isochrone_potential(1e11, 3, vertical_scale=1)
    >>> t = m.integrate([5, 0, 1], [30, 110, 25], dt=1, steps=1024, method="yoshida4")
    >>> s = scan_focal_lengths(m, t, [1, 2, 4])
    >>> assert s.scatter.shape == (1, 4, 2)
    """
    if not isinstance(model, PotentialModel) or symmetry(model, np.array([0.0, 0.0, 1.0])) != "axisymmetric":
        raise ValueError("Supply a flattened, reflection-symmetric axisymmetric model aligned with z.")
    lengths = physical(focal_lengths, "kpc", "focal_lengths")
    if lengths.ndim != 1 or not len(lengths) or (np.diff(lengths) <= 0).any() or lengths[0] <= 0:
        raise ValueError("Use a nonempty increasing sequence of positive focal lengths.")
    count = as_integer(samples, "samples", 32)
    minimum = scalar_in_units(min_coverage, None, "min_coverage")
    tolerance = scalar_in_units(max_drift, None, "max_drift")
    if count % 2 or not 0.5 < minimum <= 1 or not 0 < tolerance < 1:
        raise ValueError("Use even samples, min_coverage in (0.5,1] and max_drift in (0,1).")
    if not isinstance(track, OrbitTrack):
        raise TypeError("Supply an OrbitTrack including energy and velocities.")
    t, p, v, _, omega, _ = orbit_samples(track, "inertial", True, 0.0)
    assert v is not None
    if omega:
        raise ValueError("Use a static field for all segments of the track.")
    quality = track_quality(track, p.shape[1])
    test_field = model.quality_summary(p)
    if test_field:
        quality.update(
            scan_potential_quality=test_field["potential_quality"],
            scan_in_sample_bounds=test_field["in_sample_bounds"].all(axis=0),
        )
    energy, torque = orbit_drift(track, p, v)
    half = min(len(t), count) // 2
    indices = np.concatenate(
        [np.linspace(segment[0], segment[-1], half, dtype=int) for segment in np.array_split(np.arange(len(t)), 2)]
    )
    x, u = p[indices], v[indices]
    v2 = (u * u).sum(axis=-1)
    scale = np.sqrt(np.mean((x[:half] ** 2).sum(axis=-1), axis=0) * v2[:half].mean(axis=0))
    scale[scale == 0] = np.nan
    expected = physical(track["energy"], ENERGY, "energy")[indices]
    error = np.abs(np.asarray(model.potential(x)) + 0.5 * v2 - expected).max(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mismatch = error / v2.mean(axis=0)
    excursions = _excursions(p, v)
    candidates = np.r_[np.nan, lengths]
    shape = (p.shape[1], len(candidates), 2)
    coverage, scatter, mean = np.empty(shape), np.empty(shape), np.empty((*shape, 3))
    freq_coverage, freq_scatter, freq_mean = (np.empty_like(mean) for _ in range(3))
    for k, length in enumerate(candidates):
        a = orbital_actions(
            model,
            x.reshape(-1, 3),
            u.reshape(-1, 3),
            method="staeckel",
            focal_length=None if k == 0 else length,
            order=order,
            rtol=rtol,
            max_defect=max_defect,
        )
        for j, part in enumerate(np.split(np.asarray(a.actions).reshape(x.shape), 2)):
            coverage[:, k, j], scatter[:, k, j], mean[:, k, j] = _moments(part, scale)
        for j, rates in enumerate(np.split(np.asarray(a.frequencies).reshape(x.shape), 2)):
            freq_coverage[:, k, j], freq_scatter[:, k, j], freq_mean[:, k, j] = _frequency_moments(rates)
    choice, test = _training_choice(coverage, scatter, minimum)
    reason = np.select(
        [
            ~(np.maximum.reduce([energy, torque, mismatch]) <= tolerance),
            (excursions == 0).any(axis=(1, 2)),
            choice < 0,
            ~test,
        ],
        [1, 2, 3, 4],
        default=0,
    )
    return FocalScan(
        **quality,
        candidates=SimArray(candidates, "kpc"),
        coverage=coverage,
        scatter=scatter,
        mean_actions=SimArray(mean, MOMENTUM),
        frequency_coverage=freq_coverage,
        frequency_scatter=freq_scatter,
        mean_frequencies=SimArray(freq_mean, FREQUENCY),
        choice=choice,
        valid=reason == 0,
        reason=reason,
        reasons=_REASONS,
        excursions=excursions,
        indices=indices,
        scale=SimArray(scale, MOMENTUM),
        energy_drift=energy,
        lz_drift=torque,
        model_mismatch=mismatch,
        min_coverage=minimum,
        max_drift=tolerance,
        order=order,
        rtol=rtol,
        max_defect=max_defect,
        windows=("training", "validation"),
    )
