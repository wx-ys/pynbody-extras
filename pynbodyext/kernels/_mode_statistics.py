"""Paired noise estimates and phase-preserving coefficient filters."""

import numpy as np


def mode_filter(
    power: np.ndarray, noise: np.ndarray, strength: float, protected: np.ndarray, gain: np.ndarray
) -> dict[str, np.ndarray]:
    """Apply the same gain to both quadratures using the trace of their covariance."""
    if not np.isfinite(power).all() or not np.isfinite(noise).all():
        raise ValueError("Non-finite mode powers. Check physical scales.")
    if strength:
        denom = power + strength * noise
        np.divide(power, denom, out=gain, where=(denom > 0) & ~protected)
    # Observed power fraction, equivalent to SNR²/(1+SNR²). This is not a p-value.
    significance = np.divide(power, power + noise, out=np.zeros_like(power), where=power + noise > 0)
    return {"protected": protected, "significance": significance, "gain": gain, "noise_dominated": power < noise}


def _weights(x: np.ndarray) -> np.ndarray:
    """Trapezoid weights on unequal knots."""
    width = np.diff(x)
    return 0.5 * (np.r_[0.0, width] + np.r_[width, 0.0])


def _harmonic_power(r: np.ndarray, z: np.ndarray, amplitude2: np.ndarray) -> np.ndarray:
    """Volume integral of each harmonic pair with the common pi factor omitted."""
    power = np.einsum("i,j,ijm->m", r * _weights(r), _weights(z), amplitude2)
    power[1::2] += power[2::2]
    power[2::2] = power[1::2]
    return power


class GridMoments:
    """Online paired bootstrap moments at individual (R,z) knots on one grid."""

    def __init__(self, shape: tuple[int, ...]):
        self.count = 0
        self.mean = np.zeros(shape)
        self.m2 = np.zeros(shape)
        self.cross = np.zeros(shape)

    def add(self, table: np.ndarray) -> None:
        """Update means and centred products using a single resampled harmonic table."""
        self.count += 1
        residual = table - self.mean
        self.mean += residual / self.count
        delta = table - self.mean
        self.m2 += residual * delta
        self.cross[..., 1::2] += residual[..., 1::2] * delta[..., 2::2]

    def filtered(
        self,
        r: np.ndarray,
        z: np.ndarray,
        raw: np.ndarray,
        strength: float,
        protect: tuple[int | tuple[int, int, int], ...],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Keep the mean mode. Use one spatially constant gain per remaining pair."""
        if self.count == 1:
            raise ValueError("Need at least two positive-mass bootstrap draws.")
        n = raw.shape[-1]
        variance = np.maximum(self.m2[..., :n] / max(1, self.count - 1), 0.0)
        cross = self.cross[..., :n] / max(1, self.count - 1)
        power = _harmonic_power(r, z, raw**2)
        noise = _harmonic_power(r, z, variance)
        protected = np.zeros(n, dtype=bool)
        protected[0] = True
        for mode in protect:
            if isinstance(mode, int) and 0 < 2 * mode < n:
                protected[2 * mode - 1 : 2 * mode + 1] = True
        stats = mode_filter(power, noise, strength, protected, np.ones_like(power))
        stats.update(raw=raw, variance=variance, cross=cross, draw_count=np.array([self.count]))
        return raw * stats["gain"], stats
