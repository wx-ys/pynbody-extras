"""Steady line integral convolution on registered planar vector components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._lic_cache import LICCache
from ._lic_core import _prepare, _trace
from ._lic_fast import fast_lic
from ._lic_oriented import oriented_lic
from .ops import ImageOps

if TYPE_CHECKING:
    from ._types import MapLike, MaskLike
    from .data import ImageData

__all__ = ["line_integral_convolution"]


def _validate_settings(
    steps: int, step: float, kernel: str | None, seed: int, method: str = "classic", density: float | None = None
) -> None:
    if not isinstance(method, str) or method not in ("classic", "fast", "enhanced", "olic", "frolic"):
        raise ValueError(
            "Choose classic, fast, enhanced, olic or frolic. For UFLIC use unsteady_line_integral_convolution."
        )
    if method in ("olic", "frolic"):
        if kernel is not None:
            raise ValueError("Oriented methods use a fixed ramp. Omit kernel.")
        if density is not None and (
            isinstance(density, bool)
            or not isinstance(density, (float, int, np.floating, np.integer))
            or not 0 < density <= 1
        ):
            raise ValueError("density must be a seed probability in (0, 1].")
    elif density is not None:
        raise ValueError("Only olic and frolic accept density.")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer per direction.")
    if isinstance(step, bool) or not isinstance(step, (int, float, np.integer, np.floating)) or not 0 < step <= 1:
        raise ValueError("step must be in (0, 1] pixels.")
    if kernel is not None and (not isinstance(kernel, str) or kernel not in ("box", "hann")):
        raise ValueError("kernel must be 'box' or 'hann'.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")


def _laplacian(texture: np.ndarray) -> np.ndarray:
    """Eight-neighbour high pass with zero difference across missing neighbours."""
    from scipy.ndimage import convolve

    valid = np.isfinite(texture)
    stencil = np.ones((3, 3))
    count = convolve(valid.astype(float), stencil, mode="constant")
    total = convolve(np.where(valid, texture, 0.0), stencil, mode="constant")
    return count * texture - total


def line_integral_convolution(
    horizontal: MapLike,
    vertical: MapLike,
    *,
    steps: int = 16,
    step: float = 1.0,
    method: str = "classic",
    kernel: str | None = None,
    density: float | None = None,
    seed: int = 0,
    mask: MaskLike = None,
    cache: LICCache | None = None,
) -> ImageData:
    """Trace local field orientation by filtering white noise along planar streamlines.

    Supply two components in the same Cartesian screen frame. Convert world
    vectors to the detector frame before reducing them with the same support
    and weights. Detached arrays cannot establish the camera or source identity.

    Parameters
    ----------
    horizontal, vertical : ImageData, typed 2-D bin fields or array-like
        Components along increasing x and y on the same uniform grid. Raw arrays
        have shape (ny, nx). Component units must be compatible with each other,
        as must both coordinate units. Unlabelled axes use a common scale.
    steps : int, default 16
        Maximum number of samples on each side of a pixel centre.
    step : float, default 1.0
        Interval in pixel arc length, greater than zero and at most one pixel.
    method : {"classic", "fast", "enhanced", "olic", "frolic"}, default "classic"
        Direct symmetric filtering, sliding windows on shared paths, two-pass
        filtering, oriented droplet convolution or oriented disk rendering.
    kernel : {"hann", "box"} or None, optional
        Symmetric weights default to Hann, (1 + cos(pi*k/(steps+1))) / 2
        at offset k. Box gives equal weights. Omit for the two ramp methods.
    density : float or None, optional
        Independent droplet probability per valid pixel in (0, 1], default
        0.005 for olic and frolic. Omit for symmetric methods.
    seed : int, default 0
        Nonnegative seed for a local uniform white-noise generator.
    mask : array-like of bool, optional
        True selects valid pixels. Typed bin masks are oriented like the fields.
    cache : LICCache, optional
        Retain native streamline geometry for reuse on the same detector.
        Noise and convolution weights are evaluated anew on every call.

    Returns
    -------
    ImageData
        Unitless texture in [0, 1] with the horizontal map's geometry. Excluded,
        nonfinite and zero-vector pixels are NaN. Inputs are left unchanged.

    Notes
    -----
    Convert the components to pixel rates using signed spacings, interpolate
    bilinearly and normalize at each midpoint integration stage. Stop at the
    outermost pixel centres, invalid interpolation support or zero vectors.
    Classic LIC divides by surviving weights, counting the centre once.
    Fast LIC shares longer traces and averages nearby hits, so individual
    pixels may differ. Enhanced LIC convolves the eight-neighbour Laplacian
    of the first pass again, mapping its range [-8, 8] linearly to [0, 1].
    Reversing the vector field preserves these three textures.

    OLIC gathers sparse noise using a ramp with zero extension. FROLIC paints
    a string of overlapping disks per seed. Both brighten downstream. All
    five use fixed pixel lengths. Measure speed or field strength separately.

    References
    ----------
    Cabral & Leedom (1993), Imaging vector fields using line integral convolution,
    doi:10.1145/166117.166151.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import line_integral_convolution
    >>> u = np.ones((6, 8))
    >>> texture = line_integral_convolution(u, 0 * u, steps=4, seed=12)
    >>> assert texture.shape == (6, 8) and np.isfinite(texture.data).all()
    """
    _validate_settings(steps, step, kernel, seed, method, density)
    if cache is not None and not isinstance(cache, LICCache):
        raise TypeError("cache must be an LICCache instance or None.")
    first, second, field = _prepare(horizontal, vertical, mask)
    steps, step, seed = int(steps), float(step), int(seed)
    if method in ("olic", "frolic"):
        density = 0.005 if density is None else float(density)
        pixels = oriented_lic(field, steps, step, seed, density, fast=method == "frolic", cache=cache)
    else:
        kernel = kernel or "hann"
        noise = np.random.default_rng(seed).random(first.shape)
        if method == "fast":
            pixels = fast_lic(field, noise, steps, step, kernel, cache=cache)
        else:
            paths = None if cache is None else cache._paths(field, steps, step)
            pixels = _trace(field, noise, steps, step, kernel, paths)
            if method == "enhanced":
                pixels = 0.5 + _trace(field, _laplacian(pixels), steps, step, kernel, paths) / 16
    params = {
        "horizontal": first.label,
        "vertical": second.label,
        "method": method,
        "steps": steps,
        "step": step,
        "kernel": kernel if kernel is not None else "ramp",
        "density": density,
        "seed": seed,
        "masked": mask is not None,
    }
    label = {"classic": "LIC", "fast": "Fast LIC", "enhanced": "Enhanced LIC", "olic": "OLIC", "frolic": "FROLIC"}[
        method
    ]
    return ImageOps(first).derive(pixels, "line_integral_convolution", params, label=label, units=None)
