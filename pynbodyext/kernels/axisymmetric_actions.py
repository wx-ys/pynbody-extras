"""Separated meridional motion in cylindrical and prolate spheroidal coordinates."""

from dataclasses import dataclass

import numpy as np

from pynbodyext.kernels.action_integrals import Motion, Oscillation, integrate, potential_drop
from pynbodyext.kernels.orbit_units import Field
from pynbodyext.kernels.spherical_actions import Coordinates


@dataclass(frozen=True)
class MeridionalField:
    """Evaluate only points covered by the reference field, preserving per-row failures."""

    field: Field
    r_max: float
    z_max: float

    def __call__(self, r: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Evaluate the equatorial meridian, withholding positions outside the model domain."""
        good = (r >= 0) & (r <= self.r_max) & (np.abs(z) <= self.z_max) & np.isfinite(r + z)
        value = np.full(len(r), np.nan)
        if good.any():
            value[good] = self.field(np.column_stack((r[good], np.zeros(good.sum()), z[good])))[0]
        return value

    def focal(self, radius: np.ndarray, height: np.ndarray) -> np.ndarray:
        """Estimate positive squared focal lengths from the local Stäckel condition."""
        # Sample just off the plane to keep the mixed derivative measurable.
        h = 3e-5 * radius
        z = np.maximum(np.abs(height), 0.02 * radius)
        q = np.column_stack((radius, np.zeros_like(z), z))
        good = (radius + h <= self.r_max) & (z + h <= self.z_max)
        out = np.full_like(radius, np.nan)
        if not good.any():
            return out
        r, z, q, h = radius[good], z[good], q[good], h[good, None]

        def gradient(points: np.ndarray) -> np.ndarray:
            return -self.field(points)[1]

        def derivative(direction: int) -> np.ndarray:
            step = h * np.eye(3)[direction]
            return (gradient(q + step) - gradient(q - step)) / (2 * h)

        gr, _, gz = gradient(q).T
        rr, _, rz = derivative(0).T
        zr, _, zz = derivative(2).T
        with np.errstate(divide="ignore", invalid="ignore"):
            d2 = z * z - r * r + (3 * (z * gr - r * gz) + r * z * (rr - zz)) / (0.5 * (rz + zr))
        valid = np.isfinite(d2) & (d2 > 1e-7 * (z * z + r * r)) & (np.abs(rz - zr) <= 1e-3 * np.abs(rz + zr))
        out[good] = np.sqrt(np.where(valid, d2, np.nan))
        return out


@dataclass(frozen=True)
class Separated:
    """Two oscillations, the normalized mixed potential difference and a barrier diagnostic."""

    radial: Oscillation
    vertical: Oscillation
    defect: np.ndarray
    barrier: np.ndarray

    def canonical(self, phi: np.ndarray, lz: np.ndarray, *, fine: bool) -> Coordinates:
        """Invert the two-action Jacobian with respect to energy and separation constant."""
        radial = self.radial.fine if fine else self.radial.coarse
        vertical = self.vertical.fine if fine else self.vertical.coarse
        a, b, c = radial.jacobian.T
        d, e, f = vertical.jacobian.T
        det = a * e - b * d
        # A singular transformation can still have finite action integrals.
        det = np.where(np.abs(det) > 1e-12 * (np.abs(a * e) + np.abs(b * d)), det, np.nan)
        omega = np.column_stack((e, (b * f - c * e), -b)) / det[:, None]
        t, s, l = (radial.path + vertical.path).T
        wr = (t * e - s * d) / det
        wz = (a * s - b * t) / det
        wp = phi + l - wr * c - wz * f
        wr[self.radial.fixed] = np.nan
        wz[self.vertical.fixed] = np.nan
        actions = np.column_stack((radial.action, lz, vertical.action))
        return Coordinates(actions, np.column_stack((wr, wp, wz)) % (2 * np.pi), omega)


def _defect(field: MeridionalField, radial: Oscillation, vertical: Oscillation, d: np.ndarray | None) -> np.ndarray:
    """Test additivity on the turning rectangle and its eight nested rectangles.

    Endpoints alone can miss a coupling with equal values at the turns.
    Use the local potential span and largest metric in each rectangle.
    """
    a, b, h = radial.lo, radial.hi, vertical.hi
    zero = np.zeros_like(a)
    origin = field(a, zero)
    nodes = (a, (a + b) * 0.5, b)
    heights = (zero, h * 0.5, h)

    def relative(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r, z = (x, y) if d is None else (x * np.cos(y), np.hypot(x, d) * np.sin(y))
        return -potential_drop(field.field, origin, field(r, z), a, zero, r - a, z)

    phi = [[zero if i == j == 0 else relative(x, y) for j, y in enumerate(heights)] for i, x in enumerate(nodes)]
    pairs = ((0, 1), (1, 2), (0, 2))
    worst = zero
    for i, j in pairs:
        for k, l in pairs:
            base = phi[i][k]
            dz, dr, both = phi[i][l] - base, phi[j][k] - base, phi[j][l] - base
            span = np.ptp(np.stack((zero, dz, dr, both)), axis=0)
            # W = x² + Δ² cos²(w) is additive. Subtracting the local
            # zero before weighting avoids a potential-gauge dependence.
            if d is not None:
                near, far = (d * np.cos(heights[k])) ** 2, (d * np.cos(heights[l])) ** 2
                maximum = nodes[j] ** 2 + near
                dz *= (nodes[i] ** 2 + far) / maximum
                both *= (nodes[j] ** 2 + far) / maximum
            residual = np.abs((both - dr) - dz)
            worst = np.maximum(worst, np.divide(residual, span, out=np.zeros_like(a), where=span != 0))
    return worst


def cylindrical_motion(
    field: MeridionalField,
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vz: np.ndarray,
    lz: np.ndarray,
    phi0: np.ndarray,
    order: int,
    gamma: float,
) -> Separated:
    """Use an additive cylinder or a fixed-radius vertical adiabatic estimate."""

    def pz2(y: np.ndarray, i: np.ndarray) -> np.ndarray:
        drop = potential_drop(
            field.field, phi0[i], field(r[i], y), r[i], np.abs(z[i]), np.zeros_like(y), y - np.abs(z[i])
        )
        return vz[i] ** 2 + 2 * drop

    def vertical_weights(y: np.ndarray, i: np.ndarray) -> np.ndarray:
        one = np.ones_like(y)
        return np.column_stack((one, 0 * one, one, 0 * one))

    vertical = integrate(
        Motion(pz2, vertical_weights, z, vz, np.maximum(r, np.abs(z)), np.full_like(r, field.z_max), vertical=True),
        order,
    )
    effective = np.abs(lz) if gamma == 0 else np.abs(lz) + gamma * vertical.fine.action
    radial = _midplane_motion(field, r, vr, lz, effective, order)
    if gamma:
        # The coarse vertical area changes the effective centrifugal
        # barrier as well as Jz. Resolve its own radial turning points.
        rough = np.abs(lz) + gamma * vertical.coarse.action
        changed = np.abs(rough - effective) > 16 * np.finfo(float).eps * effective
        if changed.any():
            other = _midplane_motion(field, r[changed], vr[changed], lz[changed], rough[changed], order)
            radial.coarse.action[changed] = other.coarse.action
    return Separated(radial, vertical, _defect(field, radial, vertical, None), np.full_like(r, np.nan))


def _midplane_motion(
    field: MeridionalField, r: np.ndarray, vr: np.ndarray, lz: np.ndarray, effective: np.ndarray, order: int
) -> Oscillation:
    """Solve the midplane motion with a prescribed angular momentum magnitude."""
    mid = field(r, np.zeros_like(r))

    def pr2(x: np.ndarray, i: np.ndarray) -> np.ndarray:
        zero = np.zeros_like(x)
        drop = potential_drop(field.field, mid[i], field(x, zero), r[i], zero, x - r[i], zero)
        return vr[i] ** 2 + 2 * drop + (effective[i] / r[i]) ** 2 * ((x - r[i]) * (x + r[i]) / x**2)

    def radial_weights(x: np.ndarray, i: np.ndarray) -> np.ndarray:
        unit = np.ones_like(x)
        return np.column_stack((unit, unit, -unit, -lz[i] / x**2))

    return integrate(Motion(pr2, radial_weights, r, vr, r, np.full_like(r, field.r_max)), order)


def _inner_barrier(
    field: MeridionalField,
    x: np.ndarray,
    delta: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
    pu: np.ndarray,
    lz: np.ndarray,
    kinetic: np.ndarray,
    phi0: np.ndarray,
    exact: bool,
) -> np.ndarray:
    """Probe the inner minimum after removing the azimuthal barrier.

    At zero Lz in the exact oblate family the boundary value alone
    distinguishes the two meridional crossings. In a general field an
    interior minimum can screen a positive central value. Sample those
    minima on the frozen cut, avoiding a potentially singular origin.
    """
    n = len(x)
    knots = np.zeros(1) if exact else np.sin(np.linspace(1e-4, np.pi / 2, 33)) ** 2
    t = x[:, None] * knots
    r = t * ca[:, None]
    z = np.hypot(t, delta[:, None]) * np.abs(sa[:, None])
    phi = field(r.ravel(), z.ravel()).reshape(t.shape)
    a = pu**2 + (delta * lz / x) ** 2
    b = 2 * kinetic[:, None] * (x[:, None] ** 2 - t * t)
    start_r = (x * ca)[:, None]
    start_z = (np.hypot(x, delta) * np.abs(sa))[:, None]
    drop = potential_drop(field.field, phi0[:, None], phi, start_r, start_z, r - start_r, z - start_z)
    c = 2 * (t * t + (delta * ca)[:, None] ** 2) * drop
    q = a[:, None] - b + c
    if exact:
        i = np.zeros(n, dtype=int)
    else:
        local = np.zeros(q.shape, bool)
        local[:, 1:-1] = (q[:, 1:-1] <= q[:, :-2]) & (q[:, 1:-1] < q[:, 2:])
        local[:, 0] = True
        i = np.argmin(np.where(local, q, np.inf), axis=1)
    row = np.arange(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return q[row, i] / (a + b[row, i] + np.abs(c[row, i]))


def prolate_motion(
    field: MeridionalField,
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vz: np.ndarray,
    lz: np.ndarray,
    phi0: np.ndarray,
    delta: np.ndarray,
    order: int,
    *,
    exact: bool,
) -> Separated:
    """Freeze the two cuts of (x²+Δ²cos²w) Phi through each measured phase point.

    R = x cos w and z = sqrt(x²+Δ²) sin w, where x = Δ sinh u.
    The radial integration measure is du = dx / sqrt(x²+Δ²).
    """
    d2 = delta**2
    q = r * r + z * z - d2
    disc = np.hypot(q, 2 * r * delta)
    x = np.sqrt(
        np.where(q >= 0, (disc + q) / 2, np.divide(2 * (r * delta) ** 2, disc - q, out=np.zeros_like(q), where=q < 0))
    )
    h = np.hypot(x, delta)
    ca, sa = r / x, z / h
    w = np.arctan2(sa, ca)
    pu = h * ca * vr + x * sa * vz
    pw = -x * sa * vr + h * ca * vz
    pu[np.abs(pu) <= 1e-13 * h * np.hypot(vr, vz)] = 0
    pw[np.abs(pw) <= 1e-13 * h * np.hypot(vr, vz)] = 0
    kinetic = 0.5 * (vr**2 + vz**2 + (lz / r) ** 2)

    def pu2(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        offset = (t - x[i]) * (t + x[i])
        ht = np.hypot(t, delta[i])
        phi = field(t * ca[i], ht * np.abs(sa[i]))
        drop = potential_drop(
            field.field, phi0[i], phi, r[i], np.abs(z[i]), (t - x[i]) * ca[i], offset * np.abs(sa[i]) / (ht + h[i])
        )
        return (
            pu[i] ** 2
            + 2 * (offset * kinetic[i] + (t * t + d2[i] * ca[i] ** 2) * drop)
            + (delta[i] * lz[i] / x[i]) ** 2 * offset / t**2
        )

    def pu_weights(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        return np.column_stack((1 / np.hypot(t, delta[i]), t * t, -np.ones_like(t), -d2[i] * lz[i] / t**2))

    def pw2(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        c = np.cos(t)
        phi = field(x[i] * c, h[i] * np.sin(t))
        offset = np.sin(np.abs(w[i]) + t) * np.sin(np.abs(w[i]) - t)
        mid = (np.abs(w[i]) + t) * 0.5
        chord = 2 * np.sin(0.5 * (t - np.abs(w[i])))
        drop = potential_drop(
            field.field, phi0[i], phi, r[i], np.abs(z[i]), -x[i] * np.sin(mid) * chord, h[i] * np.cos(mid) * chord
        )
        return (
            pw[i] ** 2
            + 2 * (d2[i] * offset * kinetic[i] + (x[i] ** 2 + d2[i] * c * c) * drop)
            + (lz[i] / ca[i]) ** 2 * offset / c**2
        )

    def pw_weights(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        c2 = np.cos(t) ** 2
        unit = np.ones_like(t)
        return np.column_stack((unit, d2[i] * c2, unit, -lz[i] / c2))

    cap = field.r_max / ca
    if np.isfinite(field.z_max):
        edge = np.divide(field.z_max, np.abs(sa), out=np.full_like(sa, np.inf), where=sa != 0)
        cap = np.minimum(cap, np.sqrt(np.maximum(0, edge**2 - d2)))
    limit = np.arcsin(np.minimum(1, field.z_max / h))
    barrier = _inner_barrier(field, x, delta, ca, sa, pu, lz, kinetic, phi0, exact)
    # The reflected-coordinate limits are continuous from either sign of
    # Lz. The azimuthal derivative itself is undefined at the reflection.
    meridional = (lz == 0) & exact
    radial = integrate(Motion(pu2, pu_weights, x, pu, x, cap), order, radial=meridional & (barrier >= 0))
    vertical = integrate(
        Motion(pw2, pw_weights, w, pw, np.ones_like(x), limit, vertical=True, pole=True),
        order,
        through_pole=meridional & (barrier <= 0),
    )
    return Separated(radial, vertical, _defect(field, radial, vertical, delta), barrier)
