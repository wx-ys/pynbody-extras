"""Check meridional actions independently on a well-resolved static orbit.

This example assumes a single regular loop in each directed section of
an even axisymmetric field. Keep the full integration and repeat with
different output spacings. An accepted area cannot certify that topology.
"""

import numpy as np
from pynbody.array import SimArray
from scipy.interpolate import CubicHermiteSpline

from pynbodyext import properties as p
from pynbodyext.analysis.action_fit import orbit_drift
from pynbodyext.analysis.frequencies import orbit_samples
from pynbodyext.kernels.orbit_units import KPC_PER_MYR, MOMENTUM


def _polygon(q, momentum):
    # Follow one graph with increasing q and the other in reverse.
    indices = [np.flatnonzero(use) for use in (momentum >= 0, momentum < 0)]
    if min(map(len, indices)) < 12:
        return np.nan
    a, b = (i[np.argsort(q[i])] for i in indices)
    j = np.r_[a, b[::-1], a[0]]
    return np.dot(np.diff(q[j]), momentum[j[1:]] + momentum[j[:-1]]) / (4 * np.pi)


def loop_action(q, momentum, *, vertical):
    """Screen one time-ordered section before integrating p dq around the polygon."""
    if len(q) < 120 or not np.isfinite(q + momentum).all() or np.ptp(q) == 0:
        return np.nan
    # Equal areas in two sections can belong to off-centre islands.
    centre = 0.0 if vertical else 0.5 * (q.max() + q.min())
    if any(np.sum((s * (q - centre) > 0) & (u * momentum > 0)) < 5 for s in (-1, 1) for u in (-1, 1)):
        return np.nan
    x = (q - q.min()) / np.ptp(q)
    phase = np.sort(np.arccos(np.clip(1 - 2 * x, -1, 1)) * np.sign(momentum))
    if np.max(np.diff(phase, append=phase[0] + 2 * np.pi)) > 0.30:
        return np.nan
    # Both signs must trace the same curve of |p| in both time windows.
    grid = 0.5 - 0.49 * np.cos(np.linspace(0, np.pi, 97))
    profiles, halves = [], []
    for rows in np.array_split(np.arange(len(q)), 2):
        halves.append(_polygon(q[rows], momentum[rows]))
        for sign in (1, -1):
            i = rows[sign * momentum[rows] > 0]
            if len(i) < 12 or x[i].min() > grid[0] or x[i].max() < grid[-1]:
                return np.nan
            j = i[np.argsort(x[i])]
            profiles.append(np.interp(grid, x[j], abs(momentum[j])))
    spread = np.ptp(profiles, axis=0) / np.max(abs(momentum))
    if spread.max() > 0.06 or np.mean(spread**2) > 0.02**2:
        return np.nan
    full = _polygon(q, momentum)
    return full if full > 0 and np.all(np.abs(halves - full) <= 0.006 * full) else np.nan


def _crossings(path, event, *, spherical=False, vertical=False):
    # Locate events on the stored samples, independently of the action estimates.
    t = event.roots(extrapolate=False)
    if len(t) < 240 or not np.isfinite(t).all() or np.min(np.diff(t)) < 4 * np.max(np.diff(path.x)):
        return [np.nan, np.nan], 0
    x, v = path(t), path(t, 1)
    radius = np.hypot(x[:, 0], x[:, 1])
    if not np.all(radius > 0):
        return [np.nan, np.nan], 0
    vr = np.sum(x[:, :2] * v[:, :2], axis=1) / radius
    if spherical:
        q, momentum = np.arctan2(x[:, 2], radius), radius * v[:, 2] - x[:, 2] * vr
    elif vertical:
        q, momentum = x[:, 2], v[:, 2]
    else:
        q, momentum = radius, vr
    slope = event(t, 1)
    values = [loop_action(q[i], momentum[i], vertical=vertical) for i in (slope > 0, slope < 0)]
    return values, len(t)


def _agree(values):
    mean = np.mean(values)
    return mean if np.ptp(values) <= 0.006 * mean else np.nan


def section_actions(track):
    """Estimate JR and Jz in kpc km/s from a single densely sampled OrbitTrack."""
    t, q, v, _, omega, _ = orbit_samples(track, "inertial", True, 0.0)
    if omega or q.shape[1] != 1:
        raise ValueError("Use one orbit in a static field.")
    assert v is not None
    energy, spin = orbit_drift(track, q, v)
    if max(energy[0], spin[0]) > 1e-4:
        return SimArray([np.nan, np.nan], MOMENTUM)
    if t[0] > t[-1]:
        t, q, v = t[::-1], q[::-1], v[::-1]
    t, q, v = (t - t[0]) * KPC_PER_MYR, q[:, 0], v[:, 0]
    path = CubicHermiteSpline(t, q, v)
    plane = CubicHermiteSpline(t, q[:, 2], v[:, 2])
    radial, _ = _crossings(path, plane)

    def turns(dim):
        x, u = q[:, :dim], v[:, :dim]
        squared = CubicHermiteSpline(t, 0.5 * np.sum(x**2, axis=1), np.sum(x * u, axis=1))
        return _crossings(path, squared.derivative(), spherical=dim == 3, vertical=True)

    cylindrical, nc = turns(2)
    spherical, ns = turns(3)
    jz = _agree(cylindrical + spherical) if abs(nc - ns) <= 2 else np.nan
    return SimArray([_agree(radial), jz], MOMENTUM)


def compare():
    """Repeat a control with an exact flattened field and two cadences."""
    model = p.isochrone_potential(1e11, 3, vertical_scale=1)
    q, v = [5, 0, 1], [30, -115, 40]
    exact = p.orbital_actions(model, q, v).actions[0, ::2]
    for dt, duration in ((2.0, 32768), (1.0, 32768), (1.0, 65536)):
        track = model.integrate(q, v, dt=dt, steps=int(duration / dt), method="yoshida4")
        print("Step and span in Myr, section and exact actions", dt, duration, section_actions(track), exact)


if __name__ == "__main__":
    compare()
