"""Peak-centred bar measurements from live or saved Fourier harmonics."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels.dynamics import _FREQUENCY
from pynbodyext.kernels.radial import validate_annuli
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import _real_scalar


def _thresholds(min_amplitude: float, phase_tolerance_deg: float, min_bins: int) -> None:
    if not _real_scalar(min_amplitude) or not 0 <= min_amplitude <= 1:
        raise ValueError("min_amplitude must lie between zero and one.")
    if not _real_scalar(phase_tolerance_deg) or not 0 <= phase_tolerance_deg <= 90:
        raise ValueError("phase_tolerance_deg must lie between zero and 90.")
    check_integer(min_bins, "min_bins")


def bar_structure(
    data: Mapping[str, Any], *, min_amplitude: float = 0.2, phase_tolerance_deg: float = 10.0, min_bins: int = 2
) -> dict[str, Any]:
    """Measure a coherent m=2 interval from live or saved Fourier harmonics.

    Parameters
    ----------
    data : mapping
        A ``FourierModes`` value from a centred, face-on disc. Supply
        ``r_min`` and ``r_max`` convertible to kpc, ``modes`` containing 2
        exactly once, and (ring, mode) arrays ``amplitude`` and ``angle``
        (convertible to radians). Optional ``pattern_speed`` has the same
        shape and units convertible to km s^-1 kpc^-1.
    min_amplitude : float, default 0.2
        Inclusive lower bound on the dimensionless amplitude in [0, 1].
    phase_tolerance_deg : float, default 10
        Maximum physical angle difference from the peak in [0, 90] degrees.
    min_bins : int, default 2
        Minimum number of contiguous qualifying rings, at least one.

    Returns
    -------
    dict
        ``detected`` and a Boolean ``mask`` over all input rings. ``length``
        is the outer edge of the last accepted ring in kpc. ``peak_radius``
        is the peak ring midpoint in kpc. ``strength``, ``angle`` (rad)
        and optional ``pattern_speed`` (km s^-1 kpc^-1) refer to that ring.

    Raises
    ------
    ValueError
        For invalid thresholds, missing or repeated m=2, overlapping or
        unordered annuli, or inconsistent (ring, mode) array shapes.

    See Also
    --------
    pynbodyext.properties.BarStructure : Bind a calculator as the source.
    pynbodyext.calculate.PeakBar : Work with saved A2 and angle2 columns.

    Notes
    -----
    Choose the strongest eligible ring, preferring the innermost tie.
    Grow on both sides while amplitudes and angles are finite and pass
    the cuts. Compare physical orientations modulo 180 degrees via
    ``abs(arg(exp(2i (angle - peak_angle)))) / 2`` in radians.
    Stop at the first failed cut or radial gap. Fewer than ``min_bins``
    qualifying rings give ``detected=False``, an all-false mask and NaN
    measurements. Spiral or tidal structure can also pass this criterion.
    The search uses only the supplied rings and needs no particle access.

    Examples
    --------
    Given a face-on stellar sample ``sim`` and ``rxy`` plan ``rings``, vary
    the threshold on one measurement. A saved mapping works the same way.

    >>> from pynbodyext.properties import FourierModes, bar_structure
    >>> data = FourierModes(rings, modes=(2,), pattern_speed=False)(sim)
    >>> bar = bar_structure(data, min_amplitude=0.3)
    >>> stricter = bar_structure(data, min_bins=len(data["r_min"]) + 1)
    >>> stricter["detected"]
    False
    """
    _thresholds(min_amplitude, phase_tolerance_deg, min_bins)
    modes = tuple(data["modes"])
    if modes.count(2) != 1:
        raise ValueError("Bar detection requires Fourier mode 2.")
    j = modes.index(2)
    lo, hi = (np.asarray(data[key].in_units("kpc"), dtype=float) for key in ("r_min", "r_max"))
    validate_annuli(lo, hi)

    def profile(name: str, unit: str | None = None) -> np.ndarray:
        array = np.asarray(data[name] if unit is None else data[name].in_units(unit), dtype=float)
        if array.shape != (len(lo), len(modes)):
            raise ValueError(f"{name} must have one row per ring and one column per mode.")
        return array[:, j]

    amplitude = profile("amplitude")
    angle = profile("angle", "rad")
    tolerance = 8 * np.finfo(float).eps
    eligible = np.isfinite(angle) & np.isfinite(amplitude) & (amplitude >= min_amplitude - tolerance)
    mask = np.zeros(len(lo), dtype=bool)
    peak = None
    if eligible.any():
        strongest = np.max(amplitude[eligible])
        peak = int(np.flatnonzero(eligible & (amplitude >= strongest - tolerance))[0])
        # Work in twice the physical angle to identify opposite bar ends.
        delta = 2 * (angle - angle[peak])
        twist = 0.5 * np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
        eligible &= twist <= np.deg2rad(phase_tolerance_deg) + tolerance
        linked = np.isclose(hi[:-1], lo[1:], rtol=tolerance, atol=0)
        left = right = peak
        while left > 0 and linked[left - 1] and eligible[left - 1]:
            left -= 1
        while right + 1 < len(lo) and linked[right] and eligible[right + 1]:
            right += 1
        if right - left + 1 >= min_bins:
            mask[left : right + 1] = True
        else:
            peak = None
    measured: dict[str, Any] = {
        "detected": peak is not None,
        "mask": mask,
        "strength": float(amplitude[peak]) if peak is not None else np.nan,
        "peak_radius": SimArray((lo[peak] + hi[peak]) / 2 if peak is not None else np.nan, "kpc"),
        "length": SimArray(hi[right] if peak is not None else np.nan, "kpc"),
        "angle": SimArray(angle[peak] if peak is not None else np.nan, "rad"),
    }
    if "pattern_speed" in data:
        omega = profile("pattern_speed", _FREQUENCY)
        measured["pattern_speed"] = SimArray(omega[peak] if peak is not None else np.nan, _FREQUENCY)
    return measured
