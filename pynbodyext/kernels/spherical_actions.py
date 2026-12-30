"""Exact spherical actions, including independent anomaly and quadrature paths."""

from typing import NamedTuple

import numpy as np

from pynbodyext.kernels.action_integrals import Integral, Motion, Oscillation, integrate, potential_drop, radial_work
from pynbodyext.kernels.orbit_units import Field


class Coordinates(NamedTuple):
    """Canonical columns in radial, signed azimuthal and vertical order."""

    actions: np.ndarray
    angles: np.ndarray
    frequencies: np.ndarray


def _canonical(
    p: np.ndarray,
    j: np.ndarray,
    angular: np.ndarray,
    jr: np.ndarray,
    wr: np.ndarray,
    correction: np.ndarray,
    omega_r: np.ndarray,
    omega_l: np.ndarray,
) -> Coordinates:
    """Rotate the angular action in the orbital plane back to the directed disc chart."""
    lz = j[:, 2]
    transverse = np.hypot(j[:, 0], j[:, 1])
    sign = np.sign(lz)
    planar = transverse <= 1e-13 * angular
    polar = np.abs(lz) <= 1e-13 * angular
    node = np.arctan2(j[:, 0], -j[:, 1])
    # atan2 of the projections onto L-hat cross node and onto node.
    psi = np.arctan2(
        p[:, 2] * transverse**2 - lz * (p[:, 0] * j[:, 0] + p[:, 1] * j[:, 1]),
        angular * (p[:, 1] * j[:, 0] - p[:, 0] * j[:, 1]),
    )
    wz = psi + correction
    wp = np.where(planar, np.arctan2(p[:, 1], p[:, 0]) + sign * correction, node + sign * wz)
    wp[polar] = np.nan
    wz[planar] = np.nan
    omega_l = np.where(angular > 0, omega_l, np.nan)
    omega_p = np.where(polar, np.nan, sign * omega_l)
    jz = np.divide(transverse**2, angular + np.abs(lz), out=np.zeros_like(lz), where=angular > 0)
    return Coordinates(
        np.column_stack((jr, lz, jz)),
        np.column_stack((wr, wp, wz)) % (2 * np.pi),
        np.column_stack((omega_r, omega_p, omega_l)),
    )


def analytic(
    p: np.ndarray, v: np.ndarray, j: np.ndarray, energy: np.ndarray, mu: float, b: float
) -> tuple[Coordinates, np.ndarray]:
    """Use the eccentric anomaly of sqrt(r²+b²), with time zero at pericentre."""
    angular = np.linalg.norm(j, axis=1)
    A = -mu / (2 * energy)
    # In a deep core both A and sqrt(r²+b²) can round to b while
    # the orbit is far from circular. Resolve their excesses directly.
    r = np.linalg.norm(p, axis=1)
    denominator = np.hypot(r, b) + b
    y = r * (r / denominator)
    c = A * (y / denominator + b * np.sum(v * v, axis=1) / mu)
    I = np.sqrt(mu * A)
    K = np.sqrt(angular**2 + 4 * mu * b)
    cosine = c - y
    sine = np.sum(p * v, axis=1) * np.sqrt(A / mu)
    ce = np.hypot(cosine, sine)
    anomaly = np.arctan2(sine, cosine)
    wr = anomaly - sine / A
    y_max = c + ce
    # Rationalize both the nearly radial inner root and the cold action.
    with np.errstate(invalid="ignore", divide="ignore"):
        y_min = (angular**2 * A / mu) / y_max
        jr = (mu * ce) ** 2 / ((mu * c + angular * I) * (I + 0.5 * (K - angular)))
        ratio = (1 + angular / K) / 2
    bounds = np.sqrt(np.column_stack((y_min * (y_min + 2 * b), y_max * (y_max + 2 * b))))
    half = 0.5 * anomaly

    def argument(offset: float) -> np.ndarray:
        return np.arctan2(np.sqrt(y_max + offset) * np.sin(half), np.sqrt(y_min + offset) * np.cos(half))

    advance = argument(0) + (2 * ratio - 1) * argument(2 * b)
    cold = ce <= 2e-13 * c
    bounds[cold] = r[cold, None]
    jr[cold] = 0
    correction = np.where(cold, 0, ratio * wr - advance)
    wr[cold] = np.nan
    omega_r = np.sqrt(mu / A**3)
    values = _canonical(p, j, angular, jr, wr, correction, omega_r, ratio * omega_r)
    return values, bounds


def numerical(
    field: Field, p: np.ndarray, v: np.ndarray, j: np.ndarray, phi: np.ndarray, order: int
) -> tuple[Coordinates, Coordinates, Oscillation]:
    """Integrate the radial momentum, flight time and in-plane azimuth independently."""
    r = np.linalg.norm(p, axis=1)
    L = np.linalg.norm(j, axis=1)
    vr = np.sum(p * v, axis=1) / r
    vr[np.abs(vr) <= 1e-13 * np.linalg.norm(v, axis=1)] = 0

    def change(start: np.ndarray, dr: np.ndarray, i: np.ndarray) -> np.ndarray:
        return 2 * radial_work(field, start, dr, L[i])

    def squared(x: np.ndarray, i: np.ndarray) -> np.ndarray:
        q = np.zeros((len(i), 3))
        q[:, 0] = x
        potential = field(q)[0]
        drop = potential_drop(field, phi[i], potential, r[i], q[:, 1], x - r[i], q[:, 1])
        return vr[i] ** 2 + 2 * drop + (L[i] / r[i]) ** 2 * ((x - r[i]) * (x + r[i]) / x**2)

    def weights(x: np.ndarray, i: np.ndarray) -> np.ndarray:
        unit = np.ones_like(x)
        return np.column_stack((unit, unit, np.zeros_like(x), -L[i] / x**2))

    motion = Motion(squared, weights, r, vr, r, np.full(len(r), np.inf), from_turn=change)
    solution = integrate(motion, order, radial=L == 0)

    def coordinates(integral: Integral) -> Coordinates:
        period, _, azimuth = integral.jacobian.T
        time, _, negative_angle = integral.path.T
        radial, angular = 1 / period, -azimuth / period
        wr = np.where(solution.fixed, np.nan, time * radial)
        correction = np.where(solution.fixed, 0, time * angular + negative_angle)
        return _canonical(p, j, L, integral.action, wr, correction, radial, angular)

    return coordinates(solution.fine), coordinates(solution.coarse), solution
