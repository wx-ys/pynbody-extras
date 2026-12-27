"""Extract continuous spectral lines from uniformly sampled real and complex data."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from scipy.fft import next_fast_len

from pynbodyext.kernels._orbit_units import FREQUENCY, KPC_PER_MYR, TIME
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import array_unit_source, scalar_in_units

__all__ = ["naff"]


def _options(n_terms: int, window_order: int, min_cycles: float) -> tuple[int, int, float]:
    count = as_integer(n_terms, "n_terms")
    order = as_integer(window_order, "window_order", 0)
    minimum = scalar_in_units(min_cycles, None, "min_cycles")
    if order > 8 or minimum < 1:
        raise ValueError("Use window_order from 0 to 8 and min_cycles >= 1.")
    return count, order, minimum


def _peak(weighted: np.ndarray, angle: np.ndarray, real: bool) -> float:
    """Seed with a padded FFT, then maximize the continuous weighted scalar product."""
    size = next_fast_len(4 * len(weighted))
    fourier = np.fft.rfft(weighted, n=size) if real else np.fft.fft(weighted, n=size)
    index = int(np.argmax(np.abs(fourier)))
    if 2 * index > size:
        index -= size
    bins = index * (len(weighted) / size)
    # Newton iteration on |<residual, exp(i nu t)>|². Bin coordinates
    # and centred phases keep derivatives on comparable numerical scales.
    for _ in range(8):
        wave = weighted * np.exp(-1j * bins * angle)
        value = wave.sum()
        first = -1j * np.dot(wave, angle)
        second = -np.dot(wave, angle * angle)
        slope = (value.conjugate() * first).real
        curvature = (value.conjugate() * second).real + abs(first) ** 2
        if curvature >= 0:
            break
        step = float(slope / curvature)
        if abs(step) > 0.5:
            break
        bins -= step
        if abs(step) < 1e-12:
            break
    return float(bins)


def _fit(
    data: np.ndarray, angle: np.ndarray, root: np.ndarray, peaks: np.ndarray, real: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, complex]:
    """Refit all amplitudes in the windowed inner product, with joint local frequency correction."""
    count = len(peaks)
    target = root * data
    for iteration in range(6):
        modes = np.exp(1j * angle[:, None] * peaks)
        if real:
            basis = np.column_stack((np.ones(len(angle)), modes.real, -modes.imag))
        else:
            basis = np.column_stack((np.ones(len(angle)), modes))
        design = root[:, None] * basis
        fit = np.linalg.lstsq(design, target, rcond=None)[0]
        residual = data - basis @ fit
        amplitudes = fit[1 : count + 1] + 1j * fit[count + 1 :] if real else fit[1:]
        if iteration == 5:
            break
        # Including both the old span and its frequency derivatives projects
        # the correction perpendicular to the fitted amplitudes. For complex
        # signals only the frequency increments must be real.
        derivative = (1j * angle * root)[:, None] * modes * amplitudes
        rhs = residual * root
        if real:
            system = np.column_stack((design, derivative.real))
        else:
            system = np.block(
                [[design.real, -design.imag, derivative.real], [design.imag, design.real, derivative.imag]]
            )
            rhs = np.concatenate((rhs.real, rhs.imag))
        change = np.linalg.lstsq(system, rhs, rcond=None)[0][-count:]
        if np.max(np.abs(change)) < 1e-12 or np.max(np.abs(change)) > 0.25:
            break
        peaks = peaks + change
    return peaks, amplitudes, residual, fit[0]


def _lines(data: np.ndarray, count: int, order: int, minimum: float) -> tuple[np.ndarray, np.ndarray, complex, float]:
    """Use frequency in bins over N sample intervals and phase at the first sample."""
    size = len(data)
    if size < 16 or 3 * count >= size:
        raise ValueError("NAFF needs at least 16 samples and more than three samples per requested line.")
    real = not np.iscomplexobj(data)
    # Fit in units comparable to the intercept column. This also keeps
    # squared norms finite for very large or very small signal units.
    with np.errstate(over="ignore"):
        centred = data - data[0]
    origin = data[0]
    if not np.isfinite(centred).all():
        centred, origin = data, 0.0
    scale = float(max(np.abs(centred.real).max(), np.abs(centred.imag).max())) or 1.0
    centred = centred / scale
    angle = (np.arange(size) - 0.5 * (size - 1)) * (2 * np.pi / size)
    window = np.hanning(size) ** order
    window /= window.sum()
    root = np.sqrt(window)
    # Subtract the first sample before computing the intercept so a constant
    # offset cannot manufacture a line through floating point summation.
    offset = window @ centred
    residual = centred - offset
    norm = float(np.linalg.norm(residual * root))
    freq = np.full(count, np.nan)
    coeff = np.full(count, np.nan + 1j * np.nan)
    peaks = np.empty(0)
    for k in range(count):
        if np.linalg.norm(residual * root) <= 1e-10 * norm:
            break
        peak = _peak(residual * window, angle, real)
        if abs(peak) < minimum - 0.5 or abs(peak) >= size / 2 - 0.5:
            break
        if np.any(np.abs(peak - peaks) < 1.0):
            break
        trial, values, remainder, dc = _fit(centred, angle, root, np.append(peaks, peak), real)
        if (
            np.any(np.abs(trial) < minimum - 1e-9)
            or np.any(np.abs(trial) >= size / 2 - 0.5)
            or np.any(np.diff(np.sort(trial)) < 1.0)
            or np.any(np.abs(values) <= 1e-10 * norm)
        ):
            break
        peaks, residual, offset = trial, remainder, dc
        freq[: k + 1] = peaks / size
        coeff[: k + 1] = values * np.exp(1j * peaks * angle[0])
    rms = float(np.sqrt(np.mean(np.abs(residual) ** 2)))
    return freq, coeff * scale, offset * scale + origin, rms * scale


def _cylindrical_lines(x: np.ndarray, dt: float, options: tuple[int, int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Measure a positive radial line and a signed azimuthal line in the supplied axes."""
    radial, azimuthal = np.full((2, x.shape[1]), np.nan)
    factor = 2 * np.pi / (dt * KPC_PER_MYR)
    for i, orbit in enumerate(x.transpose(1, 0, 2)):
        signal = orbit[:, 0] + 1j * orbit[:, 1]
        radius = np.abs(signal)
        if np.ptp(radius) > 1e-12 * np.max(radius):
            radial[i] = _lines(radius, *options)[0][0] * abs(factor)
        azimuthal[i] = _lines(signal, *options)[0][0] * factor
    return radial, azimuthal


def naff(
    signal: Any, dt: Any = 1.0, *, n_terms: int = 1, window_order: int = 2, min_cycles: float = 2.0
) -> dict[str, Any]:
    """Resolve off-grid oscillations by numerical analysis of fundamental frequencies.

    Parameters
    ----------
    signal : array-like
        Finite real or complex uniformly spaced samples (T,), T >= 16 and T > 3*n_terms.
    dt : time, default 1
        Signed sampling interval in Myr.
    n_terms : int, default 1
        Maximum number of nonconstant lines in extraction order.
    window_order : int, default 2
        Power of the Hann window, 0 (rectangular) through 8.
    min_cycles : float, default 2
        Minimum absolute frequency in Fourier bins, at least one.

    Returns
    -------
    dict
        frequency in cycles/Myr, omega in km/s/kpc, complex coefficient at the
        first sample, amplitude and phase in radians, each (n_terms,). Missing
        lines are NaN. offset and unweighted residual_rms are scalars. Amplitude,
        coefficient, offset and residual_rms retain explicit input units.

    See Also
    --------
    frequency_map : Measure Cartesian orbital lines and their drift across two windows.

    Notes
    -----
    For elapsed time t reconstruct offset + sum(c exp(2 pi i f t)). Take the real
    part for a real signal, which has nonnegative reported frequencies. Complex
    inputs retain rotation sense. Refine a padded Fourier peak by maximizing
    the continuous windowed projection. Refit the intercept and all modes by
    weighted least squares, including local joint frequency corrections.
    Stop for unresolved dominant power, separation below one bin, peaks within
    half a bin of Nyquist or weighted residuals below 1e-10 of the initial norm.
    Aliasing above Nyquist cannot be detected from the samples alone.

    References
    ----------
    Laskar (2003), Frequency map analysis and quasiperiodic decompositions.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import naff
    >>> t = np.arange(1024)
    >>> lines = naff(np.exp(-2j * np.pi * 0.037 * t))
    >>> np.testing.assert_allclose(lines["frequency"], [-0.037])
    """
    delta = scalar_in_units(dt, TIME, "dt")
    if delta == 0:
        raise ValueError("dt cannot vanish.")
    if np.ma.is_masked(signal):
        raise ValueError("NAFF requires complete data.")
    source = array_unit_source(signal)
    raw = np.asarray(source)
    if raw.ndim != 1 or raw.dtype.kind not in "iufc" or not np.isfinite(raw).all():
        raise ValueError("Supply a finite one-dimensional numeric signal.")
    data = raw.astype(complex if np.iscomplexobj(raw) else float, copy=False)
    freq, c, offset, residual = _lines(data, *_options(n_terms, window_order, min_cycles))
    if delta < 0 and not np.iscomplexobj(data):
        c = c.conj()
        freq = -freq
    frequency = freq / delta

    def measured(value: Any) -> Any:
        return SimArray(value, source.units) if units.has_unit(source) else value

    return {
        "frequency": SimArray(frequency, "Myr^-1"),
        "omega": SimArray(2 * np.pi * frequency / KPC_PER_MYR, FREQUENCY),
        "coefficient": measured(c),
        "amplitude": measured(np.abs(c)),
        "phase": SimArray(np.angle(c), "rad"),
        "offset": measured(offset),
        "residual_rms": measured(residual),
    }
