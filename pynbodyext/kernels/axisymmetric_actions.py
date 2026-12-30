"""Separated meridional motion in cylindrical and prolate spheroidal coordinates."""

from dataclasses import dataclass, replace

import numpy as np

from pynbodyext.kernels.action_integrals import Motion, Oscillation, chord_work, integrate, potential_drop, radial_work
from pynbodyext.kernels.confocal_actions import Components, ConfocalCuts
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


def crosses_axis(field: Field, r: np.ndarray, vr: np.ndarray) -> np.ndarray:
    """Require a finite, resolved crossing speed at R = 0 for a separable cylinder."""
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            center = field(np.zeros((1, 3)))[0]
    except (ValueError, ArithmeticError):
        # The declared field can exclude the axis on an otherwise regular annulus.
        return np.zeros(len(r), bool)
    points = np.zeros((len(r), 3))
    points[:, 0] = r
    zero = points[:, 1]
    drop = potential_drop(field, field(points)[0], center, r, zero, -r, zero)
    # The central separatrix has a divergent time integral.
    return vr**2 + 2 * drop > 1e-12 * (vr**2 + 2 * np.abs(drop))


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

    def change(start: np.ndarray, dr: np.ndarray, i: np.ndarray) -> np.ndarray:
        return 2 * radial_work(field.field, start, dr, effective[i])

    def pr2(x: np.ndarray, i: np.ndarray) -> np.ndarray:
        zero = np.zeros_like(x)
        drop = potential_drop(field.field, mid[i], field(x, zero), r[i], zero, x - r[i], zero)
        return vr[i] ** 2 + 2 * drop + (effective[i] / r[i]) ** 2 * ((x - r[i]) * (x + r[i]) / x**2)

    def radial_weights(x: np.ndarray, i: np.ndarray) -> np.ndarray:
        unit = np.ones_like(x)
        return np.column_stack((unit, unit, -unit, -lz[i] / x**2))

    motion = Motion(pr2, radial_weights, r, vr, r, np.full_like(r, field.r_max), from_turn=change)
    return integrate(motion, order, radial=effective == 0)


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
) -> np.ndarray:
    """Probe the inner minimum after removing the azimuthal barrier.

    An interior minimum can screen a positive central value. Sample the
    minima on the frozen cut, avoiding a potentially singular origin.
    """
    n = len(x)
    knots = np.sin(np.linspace(1e-4, np.pi / 2, 33)) ** 2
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
    local = np.zeros(q.shape, bool)
    local[:, 1:-1] = (q[:, 1:-1] <= q[:, :-2]) & (q[:, 1:-1] < q[:, 2:])
    local[:, 0] = True
    i = np.argmin(np.where(local, q, np.inf), axis=1)
    row = np.arange(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return q[row, i] / (a + b[row, i] + np.abs(c[row, i]))


def _latitude_motion(
    field: MeridionalField,
    x: np.ndarray,
    h: np.ndarray,
    d2: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
    pw: np.ndarray,
    kinetic: np.ndarray,
    lz: np.ndarray,
    phi0: np.ndarray,
    limit: np.ndarray,
    order: int,
    through: np.ndarray,
    cuts: ConfocalCuts | None,
) -> Oscillation:
    """Resolve small nonzero distances from the centrifugal pole."""
    # y = asinh(tan w), dw/dy = cos w. On an exact meridional
    # reflection use w itself, since it can reach pi/2 in finite time.
    meridional = lz == 0
    coordinate = np.arcsinh(sa / ca)
    coordinate[meridional] = np.arctan2(sa[meridional], ca[meridional])
    edge = np.where(meridional, limit, np.arcsinh(np.tan(limit)))
    edge[(limit == np.pi / 2) & ~meridional] = np.inf
    start = np.abs(coordinate)

    def pw2(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        c, s = 1 / np.cosh(t), np.tanh(t)
        mid = 0.5 * (start[i] + t)
        diff = t - start[i]
        # Difference identities retain second-order changes in cos(w)
        # near the equator and in sin(w) near the symmetry axis.
        dc = -2 * np.sinh(mid) * np.sinh(diff / 2) * c * ca[i]
        ds = np.sinh(diff) * c * ca[i]
        same = meridional[i]
        if same.any():
            c[same], s[same] = np.cos(t[same]), np.sin(t[same])
            chord = 2 * np.sin(0.5 * diff[same])
            dc[same], ds[same] = -np.sin(mid[same]) * chord, np.cos(mid[same]) * chord
        offset = dc * (ca[i] + c)
        if cuts is not None:
            return cuts.squared(i, pw[i], c * c, offset, d2[i] * s * s, radial=False)
        phi = field(x[i] * c, h[i] * s)
        drop = potential_drop(field.field, phi0[i], phi, x[i] * ca[i], h[i] * np.abs(sa[i]), x[i] * dc, h[i] * ds)
        return (
            pw[i] ** 2
            + 2 * (d2[i] * offset * kinetic[i] + (x[i] ** 2 + d2[i] * c * c) * drop)
            + (lz[i] / ca[i]) ** 2 * offset / c**2
        )

    def pw_weights(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        scale = 1 / np.cosh(t)
        c = scale.copy()
        same = meridional[i]
        if same.any():
            scale[same], c[same] = 1, np.cos(t[same])
        return np.column_stack((scale, d2[i] * c**2, np.ones_like(t), -lz[i] / c**2))

    motion = Motion(pw2, pw_weights, coordinate, pw, np.ones_like(x), edge, vertical=True)
    result = integrate(motion, order, through_pole=through)
    height = np.where(meridional, result.hi, np.arctan(np.sinh(result.hi)))
    return replace(result, hi=height)


def _prolate_limits(
    field: MeridionalField, ca: np.ndarray, sa: np.ndarray, h: np.ndarray, d2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map the physical tabulation boundary onto both coordinate cuts."""
    cap = field.r_max / ca
    if np.isfinite(field.z_max):
        edge = np.divide(field.z_max, np.abs(sa), out=np.full_like(sa, np.inf), where=sa != 0)
        cap = np.minimum(cap, np.sqrt(np.maximum(0, edge**2 - d2)))
    return cap, np.arcsin(np.minimum(1, field.z_max / h))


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
    components: Components,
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
    pu = h * ca * vr + x * sa * vz
    pw = -x * sa * vr + h * ca * vz
    pu[np.abs(pu) <= 1e-13 * h * np.hypot(vr, vz)] = 0
    pw[np.abs(pw) <= 1e-13 * h * np.hypot(vr, vz)] = 0
    kinetic = 0.5 * (vr**2 + vz**2 + (lz / r) ** 2)

    cuts = ConfocalCuts(components, x, d2, ca, sa, kinetic, pu, lz, r, z, vr, vz) if components else None

    def pu2(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        offset = (t - x[i]) * (t + x[i])
        if cuts is not None:
            return cuts.squared(i, pu[i], t * t, offset, t * t, radial=True)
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

    def pu_change(turn: np.ndarray, dr: np.ndarray, i: np.ndarray) -> np.ndarray:
        # At a turning point pu² = 0 fixes E - Phi(turn), even if the
        # absolute potential has a poorly resolved zero point.
        cos, sin, focal = ca[i], np.abs(sa[i]), delta[i]
        start = np.hypot(turn, focal)
        t = turn + dr
        offset = dr * (2 * turn + dr)
        z_shift = offset * sin / (np.hypot(t, focal) + start)
        origin = np.column_stack((turn * cos, np.zeros_like(turn), start * sin))
        shift = np.column_stack((dr * cos, np.zeros_like(dr), z_shift))
        drop = chord_work(field.field, origin, shift, 4)
        metric = turn**2 + (focal * cos) ** 2
        old = x[i] ** 2 + (focal * cos) ** 2
        angular = (focal * lz[i] / turn) ** 2
        centrifugal = angular * (turn - x[i]) * (turn + x[i]) / x[i] ** 2
        kinetic_turn = (old * kinetic[i] - 0.5 * (pu[i] ** 2 + centrifugal)) / metric
        return 2 * (offset * kinetic_turn + (metric + offset) * drop) + angular * offset / t**2

    def pu_weights(t: np.ndarray, i: np.ndarray) -> np.ndarray:
        return np.column_stack((1 / np.hypot(t, delta[i]), t * t, -np.ones_like(t), -d2[i] * lz[i] / t**2))

    cap, limit = _prolate_limits(field, ca, sa, h, d2)
    barrier = cuts.barrier if cuts is not None else _inner_barrier(field, x, delta, ca, sa, pu, lz, kinetic, phi0)
    # The reflected-coordinate limits are continuous from either sign of
    # Lz. The azimuthal derivative itself is undefined at the reflection.
    meridional = (lz == 0) & (cuts is not None)
    radial = integrate(
        Motion(pu2, pu_weights, x, pu, x, cap, from_turn=pu_change), order, radial=meridional & (barrier >= 0)
    )
    vertical = _latitude_motion(
        field, x, h, d2, ca, sa, pw, kinetic, lz, phi0, limit, order, meridional & (barrier <= 0), cuts
    )
    return Separated(radial, vertical, _defect(field, radial, vertical, delta), barrier)
