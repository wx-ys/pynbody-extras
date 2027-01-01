"""Aperture statistics, seeing and pooling of detached velocity moment maps."""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.grids import _normalize_psf
from pynbodyext.kernels.moments import grouped_mean, grouped_velocity_moments, merge_moments
from pynbodyext.util import deps
from pynbodyext.util.arrays import increasing_edges as _boundaries, required_array

_SPEED = "km s^-1"


def _quantity(value: Any, unit: str, name: str) -> float:
    value = required_array(value, name)
    if isinstance(value, str) or units.is_unit(value):
        value = units.Unit(value).ratio(unit)
    elif units.has_unit(value):
        value = value.in_units(unit)
    return _finite_scalar(value, name)


def _angle(x: float, y: float, factor: float = 1.0) -> float:
    angle = float(factor * np.degrees(np.arctan2(y, x))) % 180
    return 0.0 if angle == 180 else angle


def _position_angles(x: np.ndarray, y: np.ndarray, weight: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Undirected angles of the weighted spatial major axis and best-fit velocity gradient."""
    xy = np.column_stack((x, y))
    xy -= np.average(xy, axis=0, weights=weight)
    root = np.sqrt(weight)
    coords = xy * root[:, None]
    (xx, xy_term), (_, yy) = coords.T @ coords
    photometric = np.nan
    if np.hypot(xx - yy, 2 * xy_term) > 1e-12 * (xx + yy):
        photometric = _angle(xx - yy, 2 * xy_term, 0.5)
    kinematic = np.nan
    if len(v) >= 3 and np.ptp(v) > 0:
        dv = v - v[0]
        dv -= np.average(dv, weights=weight)
        gradient, _, rank, _ = np.linalg.lstsq(coords, root * dv, rcond=None)
        if rank == 2 and np.linalg.norm(coords @ gradient) > 1e-12 * np.linalg.norm(root * dv):
            kinematic = _angle(*gradient)
    return photometric, kinematic


def _numpy_apertures(
    x: np.ndarray, y: np.ndarray, maps: tuple[np.ndarray, ...], limits: np.ndarray, q: float, c: float, s: float
) -> np.ndarray:
    """Use centred SVD on full apertures, including any ill-conditioned native rows."""
    xx, yy = np.meshgrid(x, y, indexing="ij")
    elliptical = np.hypot(xx * c + yy * s, (yy * c - xx * s) / q)
    projected = np.hypot(xx, yy)
    flux, velocity, dispersion, area = maps
    values = np.full((len(limits), 5), np.nan)
    values[:, 0] = 0
    for row, limit in zip(values, limits, strict=True):
        use = (elliptical <= limit) & (flux > 0)
        if not np.any(use):
            continue
        row[0] = area[use].sum()
        f, v, sigma = flux[use], velocity[use], dispersion[use]
        fr = f * projected[use]
        norm = fr @ np.hypot(v, sigma)
        if norm > 0:
            row[1] = (fr @ np.abs(v)) / norm
        random = f @ (sigma * sigma)
        if random > 0:
            row[2] = np.sqrt((f @ (v * v)) / random)
        row[3], row[4] = _position_angles(xx[use], yy[use], f, v)
    return values


def _apertures(data: Mapping[str, Any], radii: np.ndarray) -> dict[str, np.ndarray]:
    edges = (np.asarray(data[key]) for key in ("x_edges", "y_edges"))
    x, y = ((edge[:-1] + edge[1:]) / 2 for edge in edges)
    angle = np.radians(data["pa_deg"])
    c, s, q = float(np.cos(angle)), float(np.sin(angle)), data["axis_ratio"]
    if not radii.size:
        # An elliptical norm on a rectangle attains its maximum at a corner.
        u, t = x[[0, -1], None], y[[0, -1]]
        radii = np.array([np.hypot(u * c + t * s, (t * c - u * s) / q).max()])
    limits = radii * (1 + 8 * np.finfo(float).eps)
    maps = tuple(np.asarray(data[k]) for k in ("weight", "velocity", "dispersion", "pixel_area"))
    native = deps._native_symbol("kinematic_apertures")
    values = None
    if native is not None and np.isfinite(limits).all() and all(a.flags.aligned for a in maps):
        values = native(x, y, *maps, limits, q, c, s)
    if values is None:
        values = _numpy_apertures(x, y, maps, limits, q, c, s)
    else:
        retry = values[:, 5] != 0
        if retry.any():
            values[retry, :5] = _numpy_apertures(x, y, maps, limits[retry], q, c, s)
    names = ("lambda_r", "v_over_sigma", "photometric_pa_deg", "kinematic_pa_deg")
    output = {name: values[:, i] for i, name in enumerate(names, start=1)}
    delta = np.abs(output["photometric_pa_deg"] - output["kinematic_pa_deg"])
    output["misalignment_deg"] = np.minimum(delta, 180 - delta)
    output["radius"] = SimArray(radii.copy(), "kpc")
    output["covered_area"] = SimArray(values[:, 0], "kpc^2")
    return output


def _maps(data: dict[str, Any], velocity: np.ndarray, dispersion: np.ndarray) -> dict[str, Any]:
    weight = np.asarray(data["weight"])
    velocity = np.where(weight > 0, velocity, np.nan)
    dispersion = np.where(weight > 0, dispersion, np.nan)
    data["velocity"] = SimArray(velocity, _SPEED)
    data["dispersion"] = SimArray(dispersion, _SPEED)
    data["v_rms"] = SimArray(np.hypot(velocity, dispersion), _SPEED)
    return data


def _finite_scalar(value: Any, name: str) -> float:
    raw = np.asarray(value)
    if raw.ndim or raw.dtype.kind not in "iuf" or not np.isfinite(raw):
        raise ValueError(f"{name} must be a finite real number.")
    return float(raw)


def validate_options(weight_field: str, band: str | None, axis_ratio: float, pa_deg: float) -> None:
    if not isinstance(weight_field, str) or not weight_field.strip():
        raise ValueError("weight_field must name a particle field.")
    if band is not None and (not isinstance(band, str) or not band.strip() or weight_field != "mass"):
        raise ValueError("Set a nonempty band or a custom weight_field, not both.")
    if not 0 < _finite_scalar(axis_ratio, "axis_ratio") <= 1:
        raise ValueError("axis_ratio must be in (0, 1].")
    _finite_scalar(pa_deg, "pa_deg")


def aperture_radii(values: Any) -> np.ndarray:
    radii = _boundaries(values, "apertures")
    if np.any(radii <= 0):
        raise ValueError("apertures must be positive.")
    return radii


def kinematic_psf(psf: ArrayLike) -> np.ndarray:
    """Validate and normalize a nonnegative detector PSF in image (y, x) order."""
    kernel = np.asarray(psf)
    if (
        np.ma.is_masked(psf)
        or kernel.ndim != 2
        or kernel.dtype.kind not in "iuf"
        or any(n % 2 == 0 for n in kernel.shape)
        or np.any(kernel < 0)
    ):
        raise ValueError("psf must be a nonnegative kernel with odd image dimensions.")
    return _normalize_psf(kernel)


def psf_stencil(
    kernel: np.ndarray, shape: tuple[int, ...]
) -> Iterator[tuple[float, tuple[slice, ...], tuple[slice, ...]]]:
    """Translate a normalized PSF over a finite detector, dropping light beyond its edges."""
    for index in zip(*np.nonzero(kernel), strict=True):
        offset = np.asarray(index) - np.asarray(kernel.shape) // 2
        if np.any(np.abs(offset) >= shape):
            continue
        src = tuple(slice(max(0, -d), -d if d > 0 else None) for d in offset)
        dst = tuple(slice(max(0, d), d if d < 0 else None) for d in offset)
        yield kernel[index], src, dst


def _blur(
    weight: np.ndarray, v: np.ndarray, s: np.ndarray, psf: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kernel = kinematic_psf(psf).T
    # Merge distributions with their centred second moments. This gives
    # the convolution of F, FV and F(V²+sigma²) without subtracting two
    # nearly equal squares for a cold stream with large systemic motion.
    total, mean, m2 = (np.zeros_like(weight) for _ in range(3))
    for fraction, src, dst in psf_stencil(kernel, weight.shape):
        incoming = fraction * weight[src]
        merge_moments(total[dst], mean[dst], m2[dst], incoming, v[src], s[src] ** 2)
    return total, mean, np.sqrt(np.divide(m2, total, out=np.zeros_like(total), where=total > 0))


def _rebin(
    weight: np.ndarray, v: np.ndarray, s: np.ndarray, bin_num: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(bin_num).T
    if labels.shape != weight.shape or labels.dtype.kind not in "iu" or np.any(labels < -1):
        raise ValueError("bin_num must be an integer image with -1 outside the partition.")
    use = (labels >= 0) & (weight > 0)
    _, group = np.unique(labels[use], return_inverse=True)
    size = int(group.max(initial=-1)) + 1
    f = weight[use]
    speed, between = grouped_velocity_moments(v[use], group, f, size)
    within = grouped_mean(s[use] ** 2, group, f, size)
    velocity, sigma = np.zeros_like(v), np.zeros_like(s)
    velocity[use] = speed[group]
    sigma[use] = np.sqrt(within + between**2)[group]
    return np.where(use, weight, 0), velocity, sigma


def project(
    data: Mapping[str, Any],
    radii: np.ndarray,
    axis_ratio: float,
    pa_deg: float,
    psf: ArrayLike | None = None,
    bin_num: ArrayLike | None = None,
) -> dict[str, Any]:
    """Mix a detached set of maps before computing the aperture statistics."""
    result = dict(data, axis_ratio=axis_ratio, pa_deg=pa_deg)
    if psf is not None or bin_num is not None:
        result = _mix(result, psf, bin_num)
    result["apertures"] = _apertures(result, radii)
    return result


def _mix(result: Mapping[str, Any], psf: ArrayLike | None, bin_num: ArrayLike | None) -> dict[str, Any]:
    weight = np.asarray(result["weight"], dtype=float)
    v, s = (np.where(weight > 0, result[key].in_units(_SPEED), 0.0) for key in ("velocity", "dispersion"))
    if psf is not None:
        for key in ("x_edges", "y_edges"):
            widths = np.diff(np.asarray(result[key]))
            if not np.allclose(widths, widths[0], rtol=1e-6, atol=0):
                raise ValueError("PSF convolution requires a uniform grid.")
        weight, v, s = _blur(weight, v, s, psf)
    if bin_num is not None:
        weight, v, s = _rebin(weight, v, s, bin_num)
    updated = dict(result)
    updated["weight"] = SimArray(weight, result["weight"].units)
    for key in ("x_edges", "y_edges"):
        updated[key] = result[key].in_units("kpc")
    updated["pixel_area"] = result["pixel_area"].in_units("kpc^2")
    return _maps(updated, v, s)
