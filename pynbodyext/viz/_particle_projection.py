"""Project validated linear RGB weights on a bounded orthographic detector."""

from typing import TYPE_CHECKING

import numpy as np
from pynbody.sph.kernels import CubicSplineKernel

from pynbodyext.util.camera import Camera, point_pixels as _pixels

from . import _gpu, _preview_sph
from .effects import _Backend, _dispatch, _use_gpu
from .sampling import _visible

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._sph.geometry import SlabGrid


def project_rgb(
    camera: Camera, xyz: np.ndarray, rgb: np.ndarray, h: np.ndarray | None, *, backend: _Backend, multiresolution: bool
) -> np.ndarray:
    """Accumulate RGB per square kpc in image order, using effective lengths in kpc."""
    if not isinstance(camera, Camera) or camera.projection != "orthographic":
        raise ValueError("Choose an orthographic camera for a particle preview.")
    axes = np.stack((camera.horizontal, camera.vertical, camera.normal))
    size = np.array([np.ptp(edge) for edge in map(np.asarray, camera.edges)] + [camera.depth])

    def render(gpu: bool) -> np.ndarray:
        if h is None:
            return _points(camera, axes, size, xyz, rgb, gpu=gpu)
        return _smooth(camera, axes, size, xyz, rgb, h, gpu=gpu, multiresolution=multiresolution)

    if _use_gpu(backend):
        result = _dispatch(backend, lambda: render(True))
        if result is not None:
            return result
    # Retry the entire input if any device batch failed.
    return render(False)


def _points(
    camera: Camera, axes: np.ndarray, size: np.ndarray, xyz: np.ndarray, rgb: np.ndarray, *, gpu: bool
) -> np.ndarray:
    """Find one pixel per point, reserving a final bin for clipped particles."""
    nx, ny = camera.resolution
    params = np.vstack((np.column_stack((axes, size)), (nx, ny, 0, 0)))
    image = np.zeros((nx * ny + 1, 3))
    block = 1 << 20
    for start in range(0, len(xyz), block):
        batch = slice(start, start + block)
        delta = xyz[batch] - camera.center
        if gpu:
            pixels = _gpu.compute(_gpu.PARTICLES, len(delta), delta, params)
            ambiguous = pixels > nx * ny
            if ambiguous.any():
                pixels[ambiguous] = _pixels(delta[ambiguous], axes, size, nx, ny)
        else:
            pixels = _pixels(delta, axes, size, nx, ny)
        for channel in range(3):
            image[:, channel] += np.bincount(pixels, weights=rgb[batch, channel], minlength=len(image))
    return image[:-1].reshape(ny, nx, 3) / ((size[0] / nx) * (size[1] / ny))


def _coarse_camera(camera: Camera, step: np.ndarray, factor: int) -> Camera:
    """Keep the detector centred and add an interpolation sample beyond each side."""
    resolution = (np.array(camera.resolution) + factor - 1) // factor + 2
    return Camera(
        camera.center, camera.normal, resolution * step * factor, camera.depth, resolution, north=camera.vertical
    )


def _add_level(image: np.ndarray, coarse: np.ndarray, factor: int) -> None:
    """Interpolate linear surface densities between physical pixel centres in strips."""

    def coordinates(n: int, padded: int) -> tuple[np.ndarray, np.ndarray]:
        centre = (np.arange(n) + 0.5 - n / 2) / factor + (padded - 1) / 2
        left = np.floor(centre).astype(np.intp)
        return left, centre - left

    y, fy = coordinates(image.shape[0], coarse.shape[0])
    x, fx = coordinates(image.shape[1], coarse.shape[1])
    for start in range(0, len(y), 64):
        rows = slice(start, start + 64)
        fraction = fy[rows, None, None]
        stripe = (1 - fraction) * coarse[y[rows]] + fraction * coarse[y[rows] + 1]
        image[rows] += (1 - fx[:, None]) * stripe[:, x] + fx[:, None] * stripe[:, x + 1]


def _smooth(
    camera: Camera,
    axes: np.ndarray,
    size: np.ndarray,
    xyz: np.ndarray,
    rgb: np.ndarray,
    h: np.ndarray,
    *,
    gpu: bool,
    multiresolution: bool,
) -> np.ndarray:
    """Group wide kernels by smoothing length and accumulate each at one resolution."""
    nx, ny = camera.resolution
    step = size[:2] / (nx, ny)
    # Require four samples per h along both axes, with at least four
    # unpadded pixels on the shorter side of any coarsened detector.
    max_level = max(0, min(nx, ny).bit_length() - 3) if multiresolution else 0
    kernel = CubicSplineKernel().projection()
    tile = _preview_sph._TILE if gpu else 1
    image = np.zeros((ny, nx, 3))
    levels: dict[int, tuple[SlabGrid, np.ndarray]] = {1: (_preview_sph._grid(camera, tile), image)}
    block = 1 << 16
    for start in range(0, len(xyz), block):
        batch = slice(start, start + block)
        local = (xyz[batch] - camera.center) @ axes.T
        keep = _visible(local, size / 2, 2 * h[batch]) & np.any(rgb[batch] != 0, axis=1)
        if not keep.any():
            continue
        if not max_level:
            grid, target = levels[1]
            _preview_sph._accumulate(grid, kernel, local[keep, :2], h[batch][keep], rgb[batch][keep], target, gpu=gpu)
            continue
        with np.errstate(over="ignore"):
            ratio = np.clip(h[batch] / (4 * step.max()), 1, 1 << max_level)
        factors = 1 << (np.frexp(ratio)[1] - 1)
        for factor in np.unique(factors[keep]):
            if factor not in levels:
                coarse = _coarse_camera(camera, step, int(factor))
                target = np.zeros((*coarse.resolution[::-1], 3))
                levels[int(factor)] = _preview_sph._grid(coarse, tile), target
            grid, target = levels[factor]
            rows = keep & (factors == factor)
            _preview_sph._accumulate(grid, kernel, local[rows, :2], h[batch][rows], rgb[batch][rows], target, gpu=gpu)
    for factor, (_, samples) in levels.items():
        if factor > 1:
            _add_level(image, samples, factor)
    return image
