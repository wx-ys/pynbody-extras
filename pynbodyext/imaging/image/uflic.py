"""Unsteady flow LIC with forward scattering on a registered detector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pynbody import units
from scipy.ndimage import convolve

from pynbodyext.imaging.registration import check_edges, factor
from pynbodyext.util import deps
from pynbodyext.util.arrays import array_unit_context, scaled_values

from ._lic_core import _prepare, _sample
from .data import ImageData, as_image
from .ops import ImageOps

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

    from ._types import MapLike, MaskLike

__all__ = ["unsteady_line_integral_convolution"]


def _physical(image: ImageData) -> bool:
    return image.units is not None and not isinstance(image.units, units.NoUnit)


def _timestamps(times: ArrayLike, horizontal: Sequence[MapLike], vertical: Sequence[MapLike]) -> np.ndarray:
    """Validate a common clock and use Myr when the velocities have physical units."""
    if np.ma.is_masked(times):
        raise ValueError("Times cannot be masked.")
    context: dict[str, float] = {}
    source = array_unit_context(times, context)
    t = np.asarray(source)
    if t.ndim != 1 or len(t) < 2 or t.dtype.kind not in "fiu" or len(t) != len(horizontal) or len(t) != len(vertical):
        raise ValueError("Supply at least two matching time and component samples.")
    t = t.astype(float)
    if units.has_unit(source):
        scale = factor(source.units, "Myr", context)
        if _physical(as_image(horizontal[0])):
            t = scaled_values(t, scale)
    if not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError("Times must be finite and strictly increasing.")
    return t


def _frame_masks(mask: MaskLike, count: int) -> Sequence[MaskLike] | np.ndarray:
    """Keep typed maps intact until _prepare checks their edges and bin order."""
    if isinstance(mask, (list, tuple)) and mask and np.ndim(mask[0]) == 2:
        moving: Sequence[MaskLike] | np.ndarray = mask
    else:
        masks = np.asanyarray(mask) if mask is not None and not isinstance(mask, ImageData) else None
        if masks is None or masks.ndim != 3:
            return (mask,) * count
        moving = masks
    if len(moving) != count:
        raise ValueError("Supply one mask per time sample.")
    return moving


def _rate_scale(image: ImageData) -> float:
    """Convert velocity per coordinate length to inverse Myr, or retain native rates."""
    if not _physical(image):
        factor(image.x_units, None, image.conversion_context)
        return 1.0
    if image.x_edges is None:
        raise ValueError("Physical velocities require length axes with explicit edges.")
    return factor(image.units, "kpc Myr^-1", image.conversion_context) / factor(
        image.x_units, "kpc", image.conversion_context
    )


def _feedback(pixels: np.ndarray, noise: np.ndarray, sharpen: float, jitter: float) -> np.ndarray:
    """Sharpen only the texture injected into the next interval, respecting invalid support."""
    valid = np.isfinite(pixels)
    kernel = np.ones((3, 3))
    count = convolve(valid.astype(float), kernel, mode="constant")
    total = convolve(np.where(valid, pixels, 0.0), kernel, mode="constant")
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    enhanced = np.clip(pixels + sharpen * (pixels - mean), 0, 1)
    return (1 - jitter) * enhanced + jitter * noise


def _deposit(total: np.ndarray, weight: np.ndarray, pos: np.ndarray, values: np.ndarray, lengths: np.ndarray) -> None:
    """Splat a set of segment centres bilinearly into the current time bucket."""
    ny, nx = total.shape
    i, j = pos.real.astype(np.intp), pos.imag.astype(np.intp)
    fx, fy = pos.real - i, pos.imag - j
    for row, wy in ((j, 1 - fy), (np.minimum(j + 1, ny - 1), fy)):
        for col, wx in ((i, 1 - fx), (np.minimum(i + 1, nx - 1), fx)):
            ids = row * nx + col
            w = lengths * wy * wx
            weight.ravel()[:] += np.bincount(ids, w, minlength=total.size)
            total.ravel()[:] += np.bincount(ids, w * values, minlength=total.size)


def _interval(
    old: np.ndarray,
    new: np.ndarray,
    dt: float,
    step: float,
    lifetime: int,
    seeds: list[tuple[np.ndarray, np.ndarray]],
    fallback: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Advance surviving generations one interval and reduce the current bucket."""
    valid = np.isfinite(old) & np.isfinite(new)
    speed = np.maximum(np.abs(old), np.abs(new)).max(where=valid, initial=0.0)
    distance = speed * dt / step
    if not np.isfinite(distance):
        raise ValueError("Nonfinite displacement in the supplied time interval.")
    n = max(1, int(np.ceil(distance)))
    # A single midpoint can have zero speed even when the particle turns back.
    if n == 1 and np.any(old.real * new.real + old.imag * new.imag < 0):
        n = 2
    h = dt / n
    start = np.where(valid, old, np.nan)
    delta = new - start
    native = deps._native_symbol("lic_unsteady")
    if native is None:
        total, weight = _scatter_reference(start, delta, seeds, h, n, lifetime)
    else:
        total, weight, seeds[:] = native(start, delta, seeds, h, n, lifetime)
    result = np.divide(total, weight, out=fallback, where=(weight > 0) & valid)
    result[~np.isfinite(new)] = np.nan
    return np.clip(result, 0, 1), n


def _scatter_reference(
    start: np.ndarray, delta: np.ndarray, seeds: list[tuple[np.ndarray, np.ndarray]], h: float, n: int, lifetime: int
) -> tuple[np.ndarray, np.ndarray]:
    """Advance live generations in place and return ordered texture and support sums."""
    total = np.zeros(start.shape)
    weight = np.zeros_like(total)
    for age, cohort in enumerate(seeds):
        pos, values = cohort
        tangent = _sample(start, pos)
        for k in range(n):
            if not pos.size:
                break
            fraction = (k + 0.5) / n
            displacement = h * _sample(start + fraction * delta, pos + (0.5 * h) * tangent)
            end = pos + displacement
            tangent = _sample(start + ((k + 1) / n) * delta, end)
            alive = np.isfinite(tangent)
            mid = pos[alive] + 0.5 * displacement[alive]
            lengths = np.abs(displacement[alive]) * (1 - (age + fraction) / lifetime)
            pos, values, tangent = end[alive], values[alive], tangent[alive]
            _deposit(total, weight, mid, values, lengths)
        seeds[age] = pos, values
    return total, weight


def unsteady_line_integral_convolution(
    horizontal: Sequence[MapLike],
    vertical: Sequence[MapLike],
    *,
    times: ArrayLike,
    seed: int = 0,
    lifetime: int = 3,
    step: float = 0.75,
    sharpen: float = 1.0,
    jitter: float = 0.1,
    mask: MaskLike = None,
) -> tuple[ImageData, ...]:
    """Advect noise along time-dependent planar velocity paths to produce a UFLIC sequence.

    Supply at least two registered frames on one fixed uniform Cartesian detector.
    Use a common reference frame and bulk motion convention across epochs.
    Repeating one measured field illustrates frozen advection. A projected
    velocity texture cannot recover three-dimensional material trajectories.

    Parameters
    ----------
    horizontal, vertical : sequences of ImageData or arrays
        Increasing x and y velocity components. Bare arrays have shape (ny, nx)
        in pixels per time unit. For physical images provide lengths on both
        axes and velocity units on both maps. Do not normalize the speeds.
    times : array-like
        One finite, unmasked, strictly increasing time per frame. Physical
        velocity maps use Myr for bare times and convert a unit-bearing time
        vector to Myr. Raw velocity arrays use pixels per supplied time unit,
        so their time values retain their numerical scale. For example,
        pass pixels per Gyr with times in Gyr. Attach units to the whole vector.
    seed : int, default 0
        Nonnegative seed for the initial uniform noise and subsequent jitter.
    lifetime : int, default 3
        Positive number of consecutive intervals each generation can travel.
    step : float, default 0.75
        Maximum distance per midpoint integration substep, in (0, 1] pixels.
    sharpen : float, default 1.0
        Nonnegative gain on the difference from the valid 3 by 3 local mean.
    jitter : float, default 0.1
        Fraction of new uniform noise in the sharpened feedback, in [0, 1].
    mask : array-like of bool or sequence of maps, optional
        True selects valid pixels. Supply a shared 2-D mask, an array of
        shape (nt, ny, nx) or one registered image or bin field per frame.
        Missing velocities and masked entries exclude pixels by frame.

    Returns
    -------
    tuple of ImageData
        One dimensionless [0, 1] texture per input time with that frame's
        horizontal geometry and NaN outside its support. The first texture
        is the initial noise. Unreached pixels keep their preceding value
        or receive new noise on first exposure.

    Notes
    -----
    Each interval launches new seeds from the previous texture and advances
    all live generations. Linearly interpolate velocity in time and bilinearly
    in space. The largest endpoint speed sets the substep count. Use at least
    two substeps if any endpoint velocity pair has negative dot product. End paths
    leaving the pixel centres or encountering invalid interpolation support
    in either frame. Deposit each segment at its centre using bilinear weights
    times pixel length times (1 - age/lifetime), with age in frame intervals.
    Divide by accumulated weight. A normalized Laplacian enhancement and
    floating-point jitter act only on the next input. Work scales with the
    number of pixels, active generations and total substeps.

    References
    ----------
    Shen & Kao (1998), A New Line Integral Convolution Algorithm for
    Visualizing Time-Varying Flow Fields, sections 3.1 and 3.2.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import unsteady_line_integral_convolution
    >>> u = np.ones((4, 8))
    >>> frames = unsteady_line_integral_convolution([u, u], [0 * u, u], times=[0, 1])
    >>> assert len(frames) == 2 and np.isfinite(frames[1].data).all()
    """
    t = _timestamps(times, horizontal, vertical)
    for key, count, lo in (("seed", seed, 0), ("lifetime", lifetime, 1)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < lo:
            raise ValueError(f"{key} must be an integer of at least {lo}.")
    for value in (step, sharpen, jitter):
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int, np.floating, np.integer))
            or not np.isfinite(value)
        ):
            raise ValueError("step, sharpen and jitter must be finite numbers.")
    if not 0 < step <= 1 or not 0 <= jitter <= 1 or sharpen < 0:
        raise ValueError("Require 0 < step <= 1, 0 <= jitter <= 1 and sharpen >= 0.")
    masks = _frame_masks(mask, len(t))
    rng = np.random.default_rng(seed)
    seeds: list[tuple[np.ndarray, np.ndarray]] = []
    frames: list[ImageData] = []
    reference = None
    previous = None
    timestamps = tuple(t.tolist())
    for i, (u, v) in enumerate(zip(horizontal, vertical, strict=True)):
        first, second, field = _prepare(u, v, masks[i], keep_zero=True)
        field *= _rate_scale(first)
        noise = rng.random(field.shape)
        if reference is None or previous is None:
            reference = first
            pixels = np.where(np.isfinite(field), noise, np.nan)
            n = 0
        else:
            if first.shape != reference.shape:
                raise ValueError("All velocity fields must have the same shape.")
            check_edges(
                first,
                (reference.x_edges, reference.y_edges),
                (reference.x_units, reference.y_units),
                reference.conversion_context,
            )
            feedback = pixels if i == 1 else _feedback(pixels, noise, sharpen, jitter)
            y, x = np.nonzero(np.isfinite(previous))
            seeds.insert(0, (x + 1j * y, feedback[y, x]))
            del seeds[lifetime:]
            fallback = np.where(np.isfinite(pixels), pixels, noise)
            pixels, n = _interval(previous, field, t[i] - t[i - 1], step, lifetime, seeds, fallback)
        params = {
            "horizontal": first.label,
            "vertical": second.label,
            "time": float(t[i]),
            "frame": i,
            "times": timestamps,
            "substeps": n,
            "lifetime": int(lifetime),
            "seed": int(seed),
            "sharpen": float(sharpen),
            "step": float(step),
            "jitter": float(jitter),
            "masked": mask is not None,
        }
        frames.append(
            ImageOps(first).derive(pixels, "unsteady_line_integral_convolution", params, label="UFLIC", units=None)
        )
        previous = field
    return tuple(frames)
