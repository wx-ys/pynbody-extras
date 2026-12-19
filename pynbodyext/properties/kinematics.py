"""Projected velocity moments in the active frame and their aperture statistics."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PropertyBase
from pynbodyext.calculate.bins.statistics import Dispersion, Mean
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for

from ._gas import _boundaries, gas_scalar
from .observables import _grid

__all__ = ["ProjectedKinematics", "combine_kinematics"]

_SPEED = "km s^-1"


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
    if field == "mass":
        return gas_scalar(sim, field, "Msol"), "Msol"
    with sim.lazy_derive_off:
        array = sim[field]
    unit = array.units if units.has_unit(array) else "1"
    return gas_scalar(sim, field, unit), unit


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


def _maps(data: dict[str, Any], radii: np.ndarray, velocity: np.ndarray, dispersion: np.ndarray) -> dict[str, Any]:
    weight = np.asarray(data["weight"])
    velocity = np.where(weight > 0, velocity, np.nan)
    dispersion = np.where(weight > 0, dispersion, np.nan)
    data["velocity"] = SimArray(velocity, _SPEED)
    data["dispersion"] = SimArray(dispersion, _SPEED)
    data["v_rms"] = SimArray(np.hypot(velocity, dispersion), _SPEED)
    data["apertures"] = _apertures(data, radii)
    return data


def _finite_scalar(value: Any, name: str) -> float:
    raw = np.asarray(value)
    if raw.ndim or raw.dtype.kind not in "iuf" or not np.isfinite(raw):
        raise ValueError(f"{name} must be a finite real number.")
    return float(raw)


@PropertyBase.dataclass
class ProjectedKinematics(PropertyBase[dict[str, Any]]):
    """Measure projected velocity maps and cumulative aperture diagnostics.

    Parameters
    ----------
    bins : BinND
        A common Cartesian grid on two axes. Use the remaining axis for
        line-of-sight velocity, positive for recession. Centre the target
        before measurement and apply rotations to the calculator or Pipeline.
    weight_field : str, default "mass"
        Particle masses in Msol or a supplied nonnegative scalar field such
        as band luminosity, retained in its own units.
    band : str, optional
        Select stars and use 10**(-0.4 * magnitude) instead of mass. Reads
        the corresponding Pynbody field (e.g. V_mag). Precompute it to fix
        the stellar population model or supply explicit linear weights.
    systemic_velocity : float or unit-like, default 0
        Velocity subtracted from the line of sight. Numbers use km/s.
    apertures : sequence, optional
        Increasing positive semi-major radii, numbers in kpc. Include
        pixel centres on each boundary. Default to one aperture spanning
        the full grid. Each aperture is centred on the origin.
    axis_ratio, pa_deg : float
        Minor-to-major axis ratio and angle from the first grid axis
        towards the second in degrees. Defaults give circular apertures.

    Returns
    -------
    dict
        Grid geometry and count, weight, velocity, dispersion and v_rms
        maps in (nx, ny) order. Speeds are in km/s. The apertures entry
        contains radius (kpc), covered_area (kpc² of positive weight),
        lambda_r = sum(F R |V|) / sum(F R v_rms) with circular projected
        radius R, and v_over_sigma = sqrt(sum(F V²) / sum(F sigma²)).
        F denotes the pixel weight. The undirected angles photometric_pa_deg
        and kinematic_pa_deg describe the major axis of the projected
        weights and a weighted planar velocity gradient with free intercept.
        misalignment_deg folds their difference into [0, 90]. Undefined
        moments, degenerate axes and ratios with zero denominator are NaN.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-2, 0, 2])
    >>> measurement = ProjectedKinematics(grid, apertures=["1 kpc", "2 kpc"])
    >>> measurement(sim.star)["apertures"]["lambda_r"]  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.ProjectedKinematics"

    bins: Param[BinNDResult]
    weight_field: str = Param.static(default="mass", kw_only=True)
    band: str | None = Param.static(default=None, kw_only=True)
    systemic_velocity: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    apertures: Param[Any] = Param(default=(), target_units="kpc", kw_only=True)
    axis_ratio: float = Param.static(default=1.0, kw_only=True)
    pa_deg: float = Param.static(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to ProjectedKinematics or its Pipeline instead of bins.")
        if not isinstance(self.weight_field, str) or not self.weight_field.strip():
            raise ValueError("weight_field must name a particle field.")
        if self.band is not None and (
            not isinstance(self.band, str) or not self.band.strip() or self.weight_field != "mass"
        ):
            raise ValueError("Set a nonempty band or a custom weight_field, not both.")
        if not 0 < _finite_scalar(self.axis_ratio, "axis_ratio") <= 1:
            raise ValueError("axis_ratio must be in (0, 1].")
        _finite_scalar(self.pa_deg, "pa_deg")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        values = super().resolve_params(runtime)
        if isinstance(values["apertures"], (list, tuple)):
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "apertures"))
            values["apertures"] = [resolve_value_for(resolver, r, target_units="kpc") for r in values["apertures"]]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        radii = _boundaries(params.apertures, "apertures")
        if np.any(radii <= 0):
            raise ValueError("apertures must be positive.")
        systemic = _finite_scalar(params.systemic_velocity, "systemic_velocity")
        weights, unit = _weights(sim, params.weight_field, params.band)
        bins = params.bins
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
            axis_ratio=params.axis_ratio,
            pa_deg=params.pa_deg,
            systemic_velocity=SimArray(systemic, _SPEED),
            band=params.band,
            weight_field=params.weight_field if params.band is None else None,
        )
        return _maps(result, radii, mean.reshape(shape), sigma.reshape(shape))


def _blur(
    weight: np.ndarray, v: np.ndarray, s: np.ndarray, psf: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from pynbodyext.plot.image.psf import normalize_psf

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


def combine_kinematics(
    result: Mapping[str, Any], *, psf: ArrayLike | None = None, bin_num: ArrayLike | None = None
) -> dict[str, Any]:
    """Mix velocity moments from a live or detached ProjectedKinematics result.

    Both optional inputs use image order (ny, nx). Apply an odd, nonnegative
    PSF kernel to uniform pixels with zero padding, losing flux beyond the
    frame. Then pool moments within each integer group, e.g. AdaptiveMap.bin_num.
    Pixels labelled -1 are excluded. Each retained pixel keeps its local
    weight and receives the group velocity and dispersion. This preserves
    total weight when measuring the recomputed aperture profiles. The count
    map always describes the original particle assignment.
    """
    if psf is None and bin_num is None:
        raise ValueError("Supply a psf or bin_num.")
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
    radii = np.asarray(result["apertures"]["radius"].in_units("kpc"))
    return _maps(updated, radii, v, s)
