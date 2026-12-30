"""Equatorial circular orbits in the azimuthal average of a frozen potential."""

from collections.abc import Callable
from typing import Any

import numpy as np
from pynbody.array import SimArray
from scipy.interpolate import PchipInterpolator

from pynbodyext.kernels.bars import annular_harmonics, bar_structure
from pynbodyext.kernels.intervals import assign_intervals
from pynbodyext.kernels.weighted_quantiles import weighted_percentiles
from pynbodyext.util.camera import orientation_basis

# Codes are persisted with their meanings. A missing field is different from escape.
REASONS = ("valid", "outside_field", "unbound", "weak_spin", "no_circular_orbit", "ambiguous_orbit")


def domain(components: tuple[dict[str, Any], ...]) -> tuple[float, float, float]:
    """Intersect all cylindrical grids in the original model frame."""
    r, lo, hi = np.inf, -np.inf, np.inf
    for part in components:
        if part["kind"] == "cylindrical":
            r = min(r, float(part["radii"][-1]))
            lo = max(lo, float(part["heights"][0]))
            hi = min(hi, float(part["heights"][-1]))
    return r, lo, hi


def angular_order(components: tuple[dict[str, Any], ...]) -> int:
    """Bound ring harmonics for spherical expansions and aligned cylindrical grids."""
    return max(
        int(np.sqrt(c["coefficients"].shape[-1])) - 1 if c["kind"] == "scf" else c["coefficients"].shape[-1] // 2
        for c in components
    )


def covered(points: np.ndarray, limits: tuple[float, float, float]) -> np.ndarray:
    """Return coverage of individual Cartesian points without extrapolating."""
    r, lo, hi = limits
    return (np.hypot(points[:, 0], points[:, 1]) <= r) & (points[:, 2] >= lo) & (points[:, 2] <= hi)


def covered_rings(radii: np.ndarray, normal: np.ndarray, limits: tuple[float, float, float]) -> np.ndarray:
    """Check complete rings, including tilted extrema between sampled azimuths."""
    r, lo, hi = limits
    height = radii * np.hypot(normal[0], normal[1])
    return (radii <= r) & (height <= min(hi, -lo))


def sampled_circles(
    radii: np.ndarray, normal: np.ndarray, bounds: tuple[float, float, float, float, float]
) -> np.ndarray:
    """Check entire matching circles against the radial and height envelope of a fit."""
    low, high, max_r, zmin, zmax = bounds
    rings = covered_rings(radii, normal, (max_r, zmin, zmax))
    return rings & (radii >= low) & (radii <= high)


def sample_curve(
    evaluate: Callable[..., Any], axis: np.ndarray, radii: np.ndarray, nphi: int, limits: tuple[float, float, float]
) -> dict[str, np.ndarray]:
    """Average potential and radial force on complete rings, preserving invalid gaps."""
    normal, x, y = orientation_basis(axis)
    theta = (2 * np.pi / nphi) * np.arange(nphi)
    direction = np.outer(np.cos(theta), x) + np.outer(np.sin(theta), y)
    r, lo, hi = limits
    good = covered_rings(radii, normal, limits)
    arrays = {k: np.full(len(radii), np.nan) for k in ("energy", "jc", "vc", "force_scatter", "vertical_force")}
    arrays["radius"] = radii
    for rows in np.array_split(np.flatnonzero(good), max(1, (good.sum() * nphi + 65535) // 65536)):
        if not rows.size:
            continue
        radius = radii[rows]
        # Round the outermost knot inwards to avoid evaluating one ulp beyond a spline.
        points = np.minimum(radius, min(r, _height_limit(normal, lo, hi)) * (1 - 1e-14))[:, None, None] * direction
        phi, force = map(np.asarray, evaluate(points))
        inward = -np.einsum("ijk,jk->ij", force, direction).mean(axis=1)
        use = inward > 0
        speed2 = np.where(use, radius * inward, np.nan)
        arrays["vc"][rows] = np.sqrt(speed2)
        arrays["energy"][rows] = phi.mean(axis=1) + 0.5 * speed2
        arrays["jc"][rows] = radius * np.sqrt(speed2)
        vertical = np.einsum("ijk,k->ij", force, normal)
        residual = force + inward[:, None, None] * direction - vertical[:, :, None] * normal
        denom = np.where(use, inward, np.nan)
        arrays["force_scatter"][rows] = np.sqrt(np.sum(residual**2, axis=2).mean(axis=1)) / denom
        arrays["vertical_force"][rows] = np.sqrt(np.mean(vertical**2, axis=1)) / denom
    return arrays


def _height_limit(axis: np.ndarray, lo: float, hi: float) -> float:
    sine = np.hypot(axis[0], axis[1])
    return float(min(hi, -lo) / sine) if sine else np.inf


def radial_grid(distance: np.ndarray, limits: tuple[float, float, float], axis: np.ndarray) -> np.ndarray:
    """Bracket tracer scales and resolve the edge of a finite field."""
    r, lo, hi = limits
    positive = distance[distance > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    stop = min(r, _height_limit(axis, lo, hi), max(scale, float(distance.max(initial=0))) * 128)
    start = min(scale * 1e-5, stop * 1e-6, float(positive.min(initial=scale)) * 0.01)
    return np.geomspace(start, stop, 1024)


def _runs(mask: np.ndarray) -> np.ndarray:
    """Inclusive runs of edges, returned as the two endpoint node indices."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def lookup(
    curve: dict[str, np.ndarray], energy: np.ndarray, radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Invert each contiguous stable branch. Never sort across a turn or a gap."""
    e, j, r = curve["energy"], curve["jc"], curve["radius"]
    jc, local, rc = (np.full_like(energy, np.nan, dtype=float) for _ in range(3))
    hits = np.zeros(len(energy), dtype=int)
    valid = np.isfinite(j) & np.isfinite(e) & (j > 0)
    adjacent = valid[1:] & valid[:-1]
    stable = adjacent & (np.diff(e) > 0) & (np.diff(j) > 0)
    for a, b in _runs(adjacent):
        use = (radius >= r[a]) & (radius <= r[b])
        local[use] = PchipInterpolator(r[a : b + 1], j[a : b + 1], extrapolate=False)(radius[use])
    for a, b in _runs(stable):
        use = (energy >= e[a]) & (energy <= e[b])
        hits[use] += 1
        both = np.stack((j[a : b + 1], r[a : b + 1]), axis=1)
        jc[use], rc[use] = PchipInterpolator(e[a : b + 1], both, extrapolate=False)(energy[use]).T
    for a, b in _runs(adjacent & ~stable):
        # A turning point / plateau is not a uniquely stable circular orbit.
        hits[(energy >= e[a : b + 1].min()) & (energy <= e[a : b + 1].max())] += 1
    ambiguous = hits > 1
    jc[ambiguous] = rc[ambiguous] = np.nan
    return jc, rc, local, ambiguous


def angular_lengths(j: np.ndarray, p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Suppress round-off directions from almost parallel cross products."""
    length = np.linalg.norm(j, axis=1)
    threshold = 1e-12 * np.linalg.norm(p, axis=1) * np.linalg.norm(v, axis=1)
    return np.where(length > threshold, length, 0.0)


def pole_tensor(j: np.ndarray, length: np.ndarray, mass: np.ndarray, bound: np.ndarray) -> dict[str, Any]:
    """Find unsigned orbital-pole concentration even when equal opposite streams cancel."""
    keep = bound & (length > 0) & (mass > 0)
    w = mass[keep]
    total = mass[bound].sum()
    axis, fractions, spectrum = (np.full(n, np.nan) for n in (3, 2, 3))
    if w.size:
        pole = j[keep] / length[keep, None]
        values, directions = np.linalg.eigh((pole.T * (w / w.sum())) @ pole)
        spectrum = values[::-1].copy()
        if spectrum[0] - spectrum[1] > 1e-10:
            # A deterministic display sign only. Never supply this to the directed classifier.
            axis = directions[:, -1].copy()
            axis *= np.sign(axis[np.argmax(np.abs(axis))])
            dot = pole @ axis
            limit = np.cos(np.pi / 6)
            fractions = np.array([w[dot >= limit].sum(), w[dot <= -limit].sum()]) / w.sum()
    return {
        "axis": axis,
        "eigenvalues": spectrum,
        "fractions": fractions,
        "coverage": float(w.sum() / total) if total > 0 else np.nan,
    }


def _m2_profiles(
    position: np.ndarray, xy: np.ndarray, radius: np.ndarray, mass: np.ndarray, valid: np.ndarray
) -> tuple[dict[str, Any], ...]:
    """Resolve local patterns diluted by a global harmonic on two radial grids."""
    keep = valid & (mass > 0)
    if keep.sum() < 300:
        return ()
    distance = np.linalg.norm(position[keep], axis=1)
    outer = 2 * float(weighted_percentiles(distance, mass[keep], 50, method="inverted_cdf"))
    if not np.isfinite(outer) or outer <= 0:
        return ()
    keep &= (radius > 0) & (radius <= outer)
    if keep.sum() < 300:
        return ()
    w = mass[keep]
    z = xy[keep, 0] + 1j * xy[keep, 1]
    profiles = []
    for size in (16, 32):
        edges = np.linspace(0, outer, size + 1)
        index, _ = assign_intervals(radius[keep], edges[:-1], edges[1:])
        profile = annular_harmonics(index, w, z, size, (2,), 100)
        # Require independent mass support as well as a minimum raw count.
        scaled = w / w.max()
        sums = np.bincount(index, scaled, minlength=size)
        squares = np.bincount(index, scaled**2, minlength=size)
        effective = np.divide(sums**2, squares, out=np.zeros(size), where=squares > 0)
        support = (profile["count"] >= 100) & (effective >= 50)
        for key in ("amplitude", "angle", "coefficient", "phase"):
            profile[key][~support] = np.nan
        profile.update(
            r_min=SimArray(edges[:-1].copy(), "kpc"),
            r_max=SimArray(edges[1:].copy(), "kpc"),
            radius=SimArray((edges[:-1] + edges[1:]) / 2, "kpc"),
            effective_count=effective,
            supported=support,
            resolved=bool(np.any(support[:-2] & support[1:-1] & support[2:])),
        )
        profile["coherence"] = bar_structure(profile, min_bins=3)
        profiles.append(profile)
    return tuple(profiles)


def diagnostics(
    position: np.ndarray,
    velocity: np.ndarray,
    mass: np.ndarray,
    xy: np.ndarray,
    radius: np.ndarray,
    epsilon: np.ndarray,
    polar: np.ndarray,
    valid: np.ndarray,
    curve: dict[str, np.ndarray],
    rc: np.ndarray,
) -> tuple[dict[str, float], tuple[dict[str, Any], ...]]:
    """Summarize observable warning signs without assigning orbital families."""
    keep = valid & (radius > 0)
    w = mass[keep]
    a2 = np.nan
    if w.sum() > 0:
        phi = np.arctan2(xy[keep, 1], xy[keep, 0])
        a2 = float(abs(np.average(np.exp(2j * phi), weights=w)))
    radial2 = np.einsum("ij,ij->i", position, velocity) ** 2
    kinetic = np.sum(velocity**2, axis=1) * np.sum(position**2, axis=1)
    total = mass[valid].sum()

    def fraction(mask: np.ndarray) -> float:
        return float(mass[valid & mask].sum() / total) if total else np.nan

    def force_level(name: str) -> float:
        if not valid.any():
            return np.nan
        sample = np.interp(rc[valid], curve["radius"], curve[name])
        return float(np.percentile(sample, 90))

    levels = {
        "a2": a2,
        "retrograde_fraction": fraction(epsilon < -0.5),
        "inclined_fraction": fraction(polar > 0.5),
        "radial_fraction": fraction(radial2 > 0.5 * kinetic),
        "super_circular_fraction": fraction(np.abs(epsilon) > 1.01),
        "force_scatter_p90": force_level("force_scatter"),
        "vertical_force_p90": force_level("vertical_force"),
    }
    return levels, _m2_profiles(position, xy, radius, mass, valid)
