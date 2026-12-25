"""Projected velocity moments in the active frame and their aperture statistics."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._projection import _grid
from pynbodyext.calculate.bins.statistics import Dispersion, Mean
from pynbodyext.util._particle_fields import gas_scalar, scalar_weights
from pynbodyext.util.arrays import increasing_edges as _boundaries

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.result import BinNDResult

_SPEED = "km s^-1"


def _quantity(value: Any, unit: str, name: str) -> float:
    if isinstance(value, str) or units.is_unit(value):
        value = units.Unit(value).ratio(unit)
    elif units.has_unit(value):
        value = value.in_units(unit)
    return _finite_scalar(value, name)


def _weights(sim: SimSnap, field: str, band: str | None) -> tuple[np.ndarray, Any]:
    if band is not None:
        if len(sim.star) != len(sim):
            raise ValueError("Select stars before requesting a photometric band.")
        # The caller explicitly requests the stellar population model or
        # supplies a precomputed band magnitude in the normal Pynbody field.
        mag = sim[band + "_mag"]
        if mag.shape != (len(sim),) or np.asarray(mag).dtype.kind not in "iuf" or not np.isfinite(mag).all():
            raise ValueError("A finite magnitude per star is required.")
        with np.errstate(over="ignore"):
            weights = 10.0 ** (-0.4 * np.asarray(mag, dtype=float))
        if not np.isfinite(weights).all():
            raise ValueError("Band luminosities must be finite.")
        return weights, "1"
    return scalar_weights(sim, field)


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


def _apertures(data: Mapping[str, Any], radii: np.ndarray) -> dict[str, np.ndarray]:
    x, y = (np.asarray(data[key]) for key in ("x_edges", "y_edges"))
    xx, yy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, indexing="ij")
    angle = np.radians(data["pa_deg"])
    major = xx * np.cos(angle) + yy * np.sin(angle)
    minor = yy * np.cos(angle) - xx * np.sin(angle)
    elliptical = np.hypot(major, minor / data["axis_ratio"])
    projected = np.hypot(xx, yy)
    if not radii.size:
        radii = np.array([elliptical.max()])
    flux, velocity, dispersion, area = (np.asarray(data[k]) for k in ("weight", "velocity", "dispersion", "pixel_area"))
    output = {
        key: np.full(len(radii), np.nan)
        for key in ("lambda_r", "v_over_sigma", "photometric_pa_deg", "kinematic_pa_deg")
    }
    covered = np.zeros(len(radii))
    for i, radius in enumerate(radii):
        # Include centres on the boundary after unit conversions or rotations.
        use = (elliptical <= radius * (1 + 8 * np.finfo(float).eps)) & (flux > 0)
        if not np.any(use):
            continue
        covered[i] = area[use].sum()
        f, v, s = flux[use], velocity[use], dispersion[use]
        fr = f * projected[use]
        norm = fr @ np.hypot(v, s)
        if norm > 0:
            output["lambda_r"][i] = (fr @ np.abs(v)) / norm
        random = f @ (s * s)
        if random > 0:
            output["v_over_sigma"][i] = np.sqrt((f @ (v * v)) / random)
        output["photometric_pa_deg"][i], output["kinematic_pa_deg"][i] = _position_angles(xx[use], yy[use], f, v)
    delta = np.abs(output["photometric_pa_deg"] - output["kinematic_pa_deg"])
    output["misalignment_deg"] = np.minimum(delta, 180 - delta)
    output["radius"] = SimArray(radii.copy(), "kpc")
    output["covered_area"] = SimArray(covered, "kpc^2")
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


def measure(
    sim: SimSnap, bins: "BinNDResult", weight_field: str, band: str | None, systemic_velocity: float
) -> dict[str, Any]:
    """Reduce the selected particles once, preserving centred LOS dispersion."""
    systemic = _finite_scalar(systemic_velocity, "systemic_velocity")
    weights, unit = _weights(sim, weight_field, band)
    result, group = _grid(sim, bins)
    velocities = gas_scalar(sim, "v" + result["los_axis"], _SPEED, signed=True) - systemic
    inside = group >= 0
    pixels, f, v = group[inside], weights[inside], velocities[inside]
    size, shape = bins.nbins, bins.shape_bins
    weight = np.bincount(pixels, weights=f, minlength=size).reshape(shape).astype(float, copy=False)
    mean = Mean("mean").vectorized_call(v, pixels, f, size)
    sigma = Dispersion("disp").vectorized_call(v, pixels, f, size)
    result.update(
        count=np.bincount(pixels, minlength=size).reshape(shape),
        weight=SimArray(weight, unit),
        systemic_velocity=SimArray(systemic, _SPEED),
        band=band,
        weight_field=weight_field if band is None else None,
    )
    return _maps(result, mean.reshape(shape), sigma.reshape(shape))


def _blur(
    weight: np.ndarray, v: np.ndarray, s: np.ndarray, psf: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from pynbodyext.imaging.image.psf import normalize_psf

    kernel = np.asarray(psf)
    if (
        kernel.ndim != 2
        or kernel.dtype.kind not in "iuf"
        or any(n % 2 == 0 for n in kernel.shape)
        or np.any(kernel < 0)
    ):
        raise ValueError("psf must be a nonnegative kernel with odd image dimensions.")
    kernel = normalize_psf(kernel).T
    # Merge distributions with their centred second moments. This gives
    # the convolution of F, FV and F(V²+sigma²) without subtracting two
    # nearly equal squares for a cold stream with large systemic motion.
    total, mean, m2 = (np.zeros_like(weight) for _ in range(3))
    for index in zip(*np.nonzero(kernel), strict=True):
        offset = np.asarray(index) - np.asarray(kernel.shape) // 2
        if np.any(np.abs(offset) >= weight.shape):
            continue
        src = tuple(slice(max(0, -d), -d if d > 0 else None) for d in offset)
        dst = tuple(slice(max(0, d), d if d < 0 else None) for d in offset)
        incoming = kernel[index] * weight[src]
        updated = total[dst] + incoming
        fraction = np.divide(incoming, updated, out=np.zeros_like(incoming), where=updated > 0)
        delta = v[src] - mean[dst]
        m2[dst] += incoming * s[src] ** 2 + total[dst] * fraction * delta**2
        mean[dst] += fraction * delta
        total[dst] = updated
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
    mean = Mean("mean")
    speed = mean.vectorized_call(v[use], group, f, size)
    between = Dispersion("disp").vectorized_call(v[use], group, f, size)
    within = mean.vectorized_call(s[use] ** 2, group, f, size)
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
