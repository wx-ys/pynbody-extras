"""Measure conservative field errors in physical coordinates and on complete rings."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.special import eval_gegenbauer

from pynbodyext.kernels._cylindrical import MAX_HARMONIC
from pynbodyext.kernels.orbit_units import ACCELERATION, ENERGY, Field
from pynbodyext.util.arrays import scalar_in_units

TIDAL = "km^2 s^-2 kpc^-2"
DENSITY = "Msol kpc^-3"
METRICS = frozenset(
    (
        "force",
        "absolute",
        "relative",
        "direction",
        "potential",
        "potential_absolute",
        "radial",
        "vertical",
        "tangential",
        "torque",
        "radial_absolute",
        "vertical_absolute",
        "tangential_absolute",
        "torque_absolute",
        "m1",
        "m2",
        "m1_phase",
        "m2_phase",
        "density",
        "tidal",
        "mass",
        "zero_absolute",
        "m1_absolute",
        "m2_absolute",
    )
)


def inside_sample(points: np.ndarray, bounds: tuple[float, float, float, float, float]) -> np.ndarray:
    """Apply the coarse radial and vertical coverage test in physical coordinates."""
    lo, hi, max_r, low_z, high_z = bounds
    radius = np.linalg.norm(points, axis=-1)
    return (
        (radius >= lo)
        & (radius <= hi)
        & (points[..., 2] >= low_z)
        & (points[..., 2] <= high_z)
        & (np.hypot(points[..., 0], points[..., 1]) <= max_r)
    )


def limit_unit(key: str) -> str | None:
    """Return the physical unit for an absolute or angular threshold."""
    if key in ("direction", "m1_phase", "m2_phase"):
        return "deg"
    if key in ("potential_absolute", "torque_absolute"):
        return ENERGY
    if key.endswith("absolute"):
        return ACCELERATION
    return None


def normalize_limits(limits: Any) -> dict[str, Any] | None:
    """Convert physical budgets before serializing a recipe or comparing a field."""
    if limits is None:
        return None
    if not isinstance(limits, Mapping) or not limits:
        raise ValueError("Supply at least one error limit.")

    def check(key: str, value: Any) -> float:
        if key not in METRICS:
            raise ValueError(f"Unknown error limit {key!r}.")
        v = scalar_in_units(value, limit_unit(key), "limit")
        if v <= 0:
            raise ValueError("Error limits must be positive.")
        return v

    result: dict[str, Any] = {}
    for key, value in limits.items():
        if isinstance(value, Mapping):
            if not value or not isinstance(key, str) or not key.strip():
                raise ValueError("Invalid region for limits.")
            result[key] = {k: check(k, v) for k, v in value.items()}
        else:
            result[key] = check(key, value)
    return result


def reference_limits(value: Any) -> dict[str, float]:
    """Allow independent physical thresholds on the solver's checked positions."""
    if not isinstance(value, Mapping):
        value = {"force": value}
    limits = normalize_limits(value)
    if not limits or any(isinstance(v, dict) for v in limits.values()) or limits.keys() & {"density", "tidal", "mass"}:
        raise ValueError("Use force, angular or potential diagnostics for reference_limit.")
    return {"force": 0.01, **limits}


def asymptotic_mass(components: tuple[dict[str, Any], ...]) -> float | None:
    """Read the 1/r tail of every monopole. A bounded spline has no such tail."""
    total = 0.0
    for part in components:
        if part["kind"] != "scf":
            return None
        c = part["coefficients"][:, 0]
        alpha = 1.0 if part["basis"] == "plummer" else 1.5
        total += float(c @ eval_gegenbauer(np.arange(len(c)), alpha, 1.0))
    return total


def derivatives(
    field: Field, xyz: np.ndarray, steps: np.ndarray, *, scalar_check: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return -d a_i/d x_j and the independent scalar-potential Laplacian.

    Use symmetric fourth-order differences. Centre the scalar stencil before
    summation to avoid multiplying an arbitrary potential offset by large weights.
    """
    if np.any(steps <= 0) or not np.isfinite(steps).all() or np.any(np.abs(xyz) + steps[:, None] == np.abs(xyz)):
        raise ValueError("Choose a positive representable derivative step at every target.")
    h = np.empty((len(xyz), 3, 3))
    laplace = np.empty(len(xyz) if scalar_check else 0)
    offsets = np.array([-2.0, -1.0, 1.0, 2.0])[:, None, None] * np.eye(3)
    for start in range(0, len(xyz), 256):
        rows = slice(start, start + 256)
        points = xyz[rows]
        dx = steps[rows]
        grid = points[:, None, None, :] + dx[:, None, None, None] * offsets
        phi, acc = field(grid.reshape(-1, 3))
        f = acc.reshape(-1, 4, 3, 3)
        h[rows] = ((f[:, 3] - f[:, 0]) - 8 * (f[:, 2] - f[:, 1])).transpose(0, 2, 1) / (12 * dx[:, None, None])
        if not scalar_check:
            continue
        delta = phi.reshape(-1, 4, 3) - field(points)[0][:, None, None]
        laplace[rows] = (16 * (delta[:, 1] + delta[:, 2]) - (delta[:, 0] + delta[:, 3])).sum(axis=1) / (12 * dx**2)
    if not np.isfinite(h).all() or not np.isfinite(laplace).all():
        raise ValueError("Non-finite field derivative. Check step and spatial scale.")
    return h, laplace


def distribution(values: np.ndarray) -> dict[str, Any]:
    """Summarize residuals in their original units. An absent diagnostic stays absent."""
    a = np.abs(values).ravel()
    if not a.size:
        return {"count": 0, "median": None, "p90": None, "p95": None, "p99": None, "max": None, "rms": None}
    if not np.isfinite(a).all():
        raise ValueError("Non-finite error. Check field scales and the force floor.")
    a.sort()
    mid, p90, p95, p99 = np.interp(np.array([0.5, 0.9, 0.95, 0.99]) * (len(a) - 1), np.arange(len(a)), a)
    return {
        "count": a.size,
        "median": float(mid),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(a[-1]),
        "rms": rms(a),
    }


def rms(a: np.ndarray) -> float:
    """Compute the root mean square without squaring a large physical scale."""
    scale = float(np.max(np.abs(a), initial=0))
    return scale * float(np.sqrt(np.mean((a / scale) ** 2))) if scale else 0.0


def scaled(delta: np.ndarray, scale: float) -> np.ndarray:
    """A zero reference without an absolute scale resolves only exact zeros."""
    if scale:
        return delta / scale
    return np.asarray(delta != 0, dtype=float) if not delta.any() else np.empty(0)


def _add_power(power: np.ndarray, reference: np.ndarray, fitted: np.ndarray) -> None:
    """Accumulate sums of squares per mode, retaining the mean and Nyquist once."""
    lines = np.fft.rfft(np.stack((reference, fitted, fitted - reference)), norm="ortho")
    squares = np.abs(lines) ** 2
    squares[:, 1 : (len(reference) + 1) // 2] *= 2
    # Reserve the final bin for all orders above the diagnostic range.
    stop = min(squares.shape[1], power.shape[1] - 1)
    power[:, :stop] += squares[:, :stop]
    power[:, -1] += squares[:, stop:].sum(axis=1)


def _angular_resolution(power: np.ndarray, sizes: list[int], mmax: int) -> dict[str, Any] | None:
    """Discrete least-squares envelope for conservative forces on complete rings."""
    if not sizes:
        return None
    if not np.isfinite(power).all():
        raise ValueError("Non-finite azimuthal power. Check the force scale.")
    count = sum(sizes)
    truth, fit, error = power / count
    # A derivative of a periodic potential has no constant component.
    # Accumulate from high orders to retain a weak tail next to a strong bar.
    tails = truth[0] + np.cumsum(truth[:0:-1])[::-1]
    stop = min(len(tails), (min(sizes) - 1) // 2 + 1)
    floors = tuple(map(float, np.sqrt(tails[:stop])))
    resolved = mmax < stop
    return {
        "count": count,
        "rings": len(sizes),
        "mmax": mmax,
        "reference_rms": floors[0],
        "residual_rms": float(np.sqrt(error.sum())),
        "minimum_rms_by_m": floors,
        "minimum_rms": floors[mmax] if resolved else None,
        "in_band_rms": float(np.sqrt(error[1 : mmax + 1].sum())) if resolved else None,
        "leakage_rms": float(np.sqrt(fit[0] + fit[mmax + 1 :].sum())) if resolved else None,
    }


def _rings(
    points: np.ndarray,
    radius: np.ndarray,
    tangent: np.ndarray,
    truth: np.ndarray,
    floor: float,
    bulk: float,
    mmax: int | None,
) -> dict[str, Any]:
    """Extract paired complex residuals and orientations only on resolved, uniform rings."""
    result: dict[str, Any] = {"m1_missing_phase": 0, "m2_missing_phase": 0}
    ring_sizes: list[int] = []
    # Supported orders and one overflow bin. The search needs only the
    # scoring statistics, so compute spectra on the final comparison only.
    power = np.zeros((3, MAX_HARMONIC + 2)) if mmax is not None else None
    samples: dict[str, list[float]] = {
        f"m{m}{suffix}": [] for m in (1, 2) for suffix in ("", "_phase", "_reference", "_amplitude", "_absolute")
    }
    if len(radius) >= 5:
        # Group by exact height and adjacent radii before sorting azimuth. A decimal
        # bin edge can split a single physical ring across two rounded radii.
        angle = np.arctan2(points[:, 1], points[:, 0])
        z = points[:, 2]
        order = np.lexsort((radius, z))
        change = (np.abs(np.diff(radius[order])) > 1e-10 * radius[order][1:]) | (np.diff(z[order]) != 0)
        edges = np.r_[0, np.flatnonzero(change) + 1, len(order)]
        eligible = np.flatnonzero(np.diff(edges) >= 5)
        for start, stop in zip(edges[eligible], edges[eligible + 1], strict=True):
            ix = order[start:stop]
            if radius[ix[-1]] - radius[ix[0]] > 1e-10 * radius[ix[0]]:
                continue
            ix = ix[np.argsort(angle[ix])]
            a = angle[ix]
            if not np.allclose(np.diff(np.r_[a, a[0] + 2 * np.pi]), 2 * np.pi / len(ix), rtol=1e-8, atol=1e-12):
                continue
            ring_sizes.append(len(ix))
            if power is not None:
                _add_power(power, truth[ix], tangent[ix])
            for m in (1, 2):
                key = f"m{m}"
                weight = np.exp(-1j * m * a) * (2 / len(a))
                fit, ref = weight @ tangent[ix], weight @ truth[ix]
                samples[key + "_reference"].append(abs(ref))
                samples[key + "_amplitude"].append(abs(fit))
                samples[key + "_absolute"].append(abs(fit - ref))
                scale = abs(ref) if abs(ref) > floor else max(bulk, floor)
                if scale or fit == ref:
                    samples[key].append(abs(fit - ref) / scale if scale else 0.0)
                if min(abs(fit), abs(ref)) > floor:
                    phase = np.angle(fit) - np.angle(ref)
                    samples[key + "_phase"].append(abs(np.degrees(np.angle(np.exp(1j * phase)))) / m)
                elif abs(ref) > floor:
                    result[key + "_missing_phase"] += 1
    if power is not None and mmax is not None:
        result["angular_resolution"] = _angular_resolution(power, ring_sizes, mmax)
    result["ring_nphi_min"] = min(ring_sizes, default=None)
    result["ring_nphi_max"] = max(ring_sizes, default=None)
    for name, data in samples.items():
        result[name] = distribution(np.asarray(data))
    return result


def residuals(
    points: np.ndarray,
    phi: np.ndarray,
    force: np.ndarray,
    potential: np.ndarray,
    truth: np.ndarray,
    force_floor: float,
    *,
    mmax: int | None = None,
) -> dict[str, Any]:
    """Report both absolute and scaled errors without dividing by a vanishing component."""
    norm = np.linalg.norm(truth, axis=1)
    amplitude = np.linalg.norm(force, axis=1)
    err = np.linalg.norm(force - truth, axis=1)
    bulk = rms(norm)
    floor = max(force_floor, 128 * np.finfo(float).eps * float(norm.max()))
    nonzero = norm > floor
    defined = nonzero & (amplitude > floor)
    cross = np.linalg.norm(np.cross(force[defined], truth[defined]), axis=1)
    dot = np.einsum("ij,ij->i", force[defined], truth[defined])
    direction = np.degrees(np.arctan2(cross, dot))
    r = np.hypot(points[:, 0], points[:, 1])
    plane = r > 0
    x, y = (points[plane, :2] / r[plane, None]).T
    radii = np.linalg.norm(points, axis=1)
    result: dict[str, Any] = {
        "count": len(force),
        "on_axis": int((~plane).sum()),
        "zero_force": int((~nonzero).sum()),
        "missing_direction": int((~defined).sum()),
        "force_floor": float(floor),
        "force_rms": bulk,
        "radius_kpc": (float(radii.min()), float(radii.max())),
        "cylindrical_kpc": (float(r.min()), float(r.max())),
        "height_kpc": (float(points[:, 2].min()), float(points[:, 2].max())),
        "absolute": distribution(err),
        "relative": distribution(err[nonzero] / norm[nonzero]),
        "zero_absolute": distribution(err[~nonzero]),
        "direction": distribution(direction),
        "potential_absolute": distribution(phi - potential),
        "potential": distribution(scaled(phi - potential, rms(potential))),
    }
    denominator = np.where(nonzero, norm, max(floor, bulk))
    result["force"] = distribution(err / denominator if denominator.all() else scaled(err, 0))

    def cylindrical(a: np.ndarray) -> tuple[np.ndarray, ...]:
        ax, ay = a[plane, :2].T
        at = x * ay - y * ax
        # At R=0 only the radial and azimuthal unit vectors are undefined.
        torque = np.zeros_like(r)
        torque[plane] = r[plane] * at
        return x * ax + y * ay, at, a[:, 2], torque

    f, ref = cylindrical(force), cylindrical(truth)
    for name, a, b in zip(("radial", "tangential", "vertical", "torque"), f, ref, strict=True):
        measure = float(r.max()) if name == "torque" else 1.0
        size = rms(b)
        zero = size <= floor * measure
        scale = max(bulk, floor) * measure if zero else size
        result[name + "_zero"] = bool(zero)
        result[name + "_scale"] = float(scale)
        result[name + "_absolute"] = distribution(a - b)
        result[name] = distribution(scaled(a - b, scale))
    result.update(_rings(points[plane], r[plane], f[1], ref[1], floor, bulk, mmax))
    return result
