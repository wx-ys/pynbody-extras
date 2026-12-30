"""Divided differences for exact, confocal Kuzmin–Kutuzov components."""

from decimal import Context, Decimal, localcontext

import numpy as np

# (GM, equatorial scale, vertical scale), in the common physical chart.
Components = tuple[tuple[float, float, float], ...]


def _critical_barrier(r: float, z: float, vr: float, vz: float, lz: float, parts: Components) -> float:
    """Resolve a near-cancellation of the meridional separation constant."""
    # Recompute only this invariant from physical coordinates. The kinetic
    # part is focal_length² times the planar speed squared minus |L|².
    with localcontext(Context(prec=50)):
        R, Z, radial, vertical, angular = (Decimal(float(y)) for y in (r, z, vr, vz, lz))
        _, scale, height = min(parts, key=lambda part: part[1])
        d2 = Decimal(float(scale)) ** 2 - Decimal(float(height)) ** 2
        radius2 = R * R + Z * Z
        azimuth2 = (angular / R) ** 2
        value = d2 * (radial**2 + azimuth2) - (Z * radial - R * vertical) ** 2 - radius2 * azimuth2
        q = radius2 - d2
        disc = (q * q + 4 * d2 * R * R).sqrt()
        x2 = (disc + q) / 2 if q >= 0 else 2 * d2 * R * R / (disc - q)
        for mass, major, minor in parts:
            mu, a, b = Decimal(float(mass)), Decimal(float(major)), Decimal(float(minor))
            u = (a * a + x2).sqrt()
            v = (b * b + d2 * Z * Z / (x2 + d2)).sqrt()
            value += 2 * d2 * R * R * mu / ((u + v) * (u + a) * (a + v))
        return float(value)


class ConfocalCuts:
    """Evaluate both separated momenta without subtracting total potential values.

    Set U² = x²+a² and V² = b²+Δ² sin²(w) for each component.
    The metric W = U²-V² is common. W Phi = -sum GM (U-V).
    """

    def __init__(
        self,
        parts: Components,
        x: np.ndarray,
        d2: np.ndarray,
        ca: np.ndarray,
        sa: np.ndarray,
        kinetic: np.ndarray,
        pu: np.ndarray,
        lz: np.ndarray,
        r: np.ndarray,
        z: np.ndarray,
        vr: np.ndarray,
        vz: np.ndarray,
    ) -> None:
        self.x2, self.ca2, self.d2, self.lz2 = x * x, ca * ca, d2, lz * lz
        self.kinetic = kinetic
        self.energy = kinetic.copy()
        self.terms = []
        for mu, a, b in parts:
            u, v = np.hypot(x, a), np.sqrt(b * b + d2 * sa**2)
            self.terms.append((mu, a, b, u, v))
            self.energy -= mu / (u + v)
        rows = np.arange(len(x))
        centre = self._coefficient(rows, np.zeros_like(x), d2 * self.ca2, radial=True)
        inner = pu**2 + d2 * self.lz2 / self.x2
        self.constant = inner - 2 * self.x2 * centre
        scale = inner + 2 * self.x2 * (kinetic + np.abs(kinetic - centre))
        # At the box/loop boundary even the sign can be lost. Retain
        # higher precision there only when the centrifugal term is weak.
        delicate = (np.abs(self.constant) < 1e-7 * scale) & (self.lz2 < 1e-10 * scale)
        for i in np.flatnonzero(delicate):
            self.constant[i] = _critical_barrier(r[i], z[i], vr[i], vz[i], lz[i], parts)
        self.barrier = np.divide(self.constant, scale, out=np.full_like(scale, np.nan), where=scale > 0)

    def _coefficient(
        self, i: np.ndarray, argument: np.ndarray, metric: np.ndarray | None, *, radial: bool
    ) -> np.ndarray:
        """Evaluate E + sum GM/(q+q0), using the focal endpoint for metric=None."""
        value = self.energy[i] if metric is None else self.kinetic[i]
        for mu, a, b, u, v in self.terms:
            q = np.sqrt(argument + (a * a if radial else b * b))
            if metric is None:
                value += mu / (q + a)
            else:
                # Rationalize the difference from GM/(U0+V0). This also
                # works deep in the core where q and q0 round to a scale.
                denominator = (q + u[i]) * (q + v[i]) * (u[i] + v[i])
                value += (-mu if radial else mu) * metric / denominator
        return value

    def squared(
        self,
        i: np.ndarray,
        momentum: np.ndarray,
        square: np.ndarray,
        offset: np.ndarray,
        argument: np.ndarray,
        *,
        radial: bool,
    ) -> np.ndarray:
        """Use the observed momentum near it and the common invariant near either focus."""
        if radial:
            initial = self.x2[i]
            metric = square + self.d2[i] * self.ca2[i]
            angular = self.d2[i] * self.lz2[i]
        else:
            initial = self.ca2[i]
            metric = self.x2[i] + self.d2[i] * square
            angular = self.lz2[i]
        term = self._coefficient(i, argument, metric, radial=radial)
        if not radial:
            term *= self.d2[i]
        value = momentum**2 + offset * (2 * term + angular / (initial * square))
        # x=0 and cos(w)=0 use opposite signs of the same constant.
        # Recentring avoids subtracting the much larger initial momentum.
        close = square < 0.01 * initial
        if close.any():
            j, y = i[close], square[close]
            term = self._coefficient(j, argument[close], None, radial=radial)
            if not radial:
                term *= self.d2[j]
            constant = self.constant[j] if radial else -self.constant[j]
            value[close] = constant + 2 * y * term - angular[close] / y
        return value
