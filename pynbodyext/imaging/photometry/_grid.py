"""Integrate unit-flux components on image pixels before applying the detector PSF."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.image.psf import _positive_valid, _ValidFFT, convolve_psf, normalize_psf
from pynbodyext.imaging.registration import factor
from pynbodyext.util._integers import as_integer

from ._gaussian import gaussian_pixels
from ._quadrature import rule
from ._sampling import central_pixels, refine

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.imaging.image import ImageData

    from ._profiles import Law, Modes


def _axis(
    centres: np.ndarray, edges: np.ndarray | None, pad: int, scale: float, sampling: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    widths = np.ones_like(centres) if edges is None else np.diff(edges)
    detector_widths = abs(widths) * scale
    if sampling > 1:
        # Divide signed detector intervals before adding exterior kernel cells.
        # Descending axes must keep the kernel in array order.
        offsets = (np.arange(sampling) + 0.5) / sampling - 0.5
        centres = (centres[:, None] + widths[:, None] * offsets).ravel()
        widths = np.repeat(widths / sampling, sampling)
        if np.any(np.diff(centres) == 0):
            raise ValueError("Fine PSF cells are indistinguishable on this coordinate grid.")
    if pad:
        offset = np.arange(1, pad + 1) * widths[0]
        centres = np.concatenate((centres[0] - offset[::-1], centres, centres[-1] + offset))
        widths = np.pad(widths, pad, mode="edge")
    return centres * scale, abs(widths) * scale, detector_widths


def _triangles(
    density: Callable[..., np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    order: int,
    slope: float,
) -> np.ndarray:
    """Split central cells at the closest point to the cusp and grade towards it."""
    nodes, w = rule(max(20, 2 * order))
    u, t = nodes[None, :, None] + 0.5, nodes[None, None, :] + 0.5
    power = max(3.0, 2 / (2 - slope))
    radius = u**power
    jacobian = power * u ** (2 * power - 1) * w[None, :, None] * w[None, None, :]
    left, right = x - dx / 2, x + dx / 2
    bottom, top = y - dy / 2, y + dy / 2
    x0, y0 = np.clip(0.0, left, right), np.clip(0.0, bottom, top)
    flux = np.zeros_like(x)
    for side in (left, right):
        for edge in (bottom, top):
            a, b = side - x0, edge - y0
            use = (a != 0) & (b != 0)
            if not use.any():
                continue
            ax, by = a[use, None, None] * radius, b[use, None, None] * radius
            cx, cy = x0[use, None, None], y0[use, None, None]
            values = density(cx + ax, cy + by * t) + density(cx + ax * t, cy + by)
            flux[use] += np.abs(a[use] * b[use]) * np.sum(values * jacobian, axis=(1, 2))
    return flux


def _linear_weights(axis: np.ndarray, widths: np.ndarray, position: float) -> np.ndarray:
    # Centre-sampled effective PSF interpolated in pixel coordinates. Extend
    # the last interval by a virtual pixel so flux may leave the footprint.
    sign = -1 if axis[-1] < axis[0] else 1
    loc = np.interp(
        position * sign,
        np.r_[sign * axis[0] - widths[0], sign * axis, sign * axis[-1] + widths[-1]],
        np.arange(-1, len(axis) + 1),
    )
    return np.maximum(0, 1 - np.abs(np.arange(len(axis)) - loc))


@dataclass(frozen=True)
class Grid:
    """Quadrature coordinates including exterior source pixels needed by the kernel."""

    x: np.ndarray
    y: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    kernel: np.ndarray | None
    order: int
    surface_brightness: bool
    area: np.ndarray
    psf_oversample: int
    centres: tuple[np.ndarray, np.ndarray]
    widths: tuple[np.ndarray, np.ndarray]
    response: _ValidFFT | None = None

    def prepared(self) -> Grid:
        """Retain a kernel transform only when using the FFT convolution path."""
        shape = (len(self.y), len(self.x))
        if self.kernel is None or not _ValidFFT.enabled(shape, self.kernel):
            return self
        return replace(self, response=_ValidFFT(self.kernel, shape))

    @classmethod
    def prepare(cls, image: ImageData, psf: Any, order: int, surface_brightness: bool, psf_oversample: int = 1) -> Grid:
        if min(image.shape) < 1 or image.data.dtype.kind not in "iuf":
            raise ValueError("Use a nonempty real image.")
        order = as_integer(order, "order")
        if order > 16 or not isinstance(surface_brightness, bool):
            raise ValueError("Use quadrature order 1 to 16 and boolean surface_brightness.")
        sampling = as_integer(psf_oversample, "psf_oversample")
        if sampling > 1 and psf is None:
            raise ValueError("psf_oversample > 1 requires a PSF on the finer grid.")
        py = px = 0
        kernel = None
        if psf is not None:
            if not image.uniform:
                raise ValueError("PSF convolution requires uniform pixel widths along each axis.")
            raw = np.asarray(psf)
            if (
                raw.ndim != 2
                or raw.dtype.kind not in "iuf"
                or np.ma.is_masked(psf)
                or np.any(raw < 0)
                or any(n % 2 == 0 for n in raw.shape)
            ):
                raise ValueError("Supply an odd-sized, nonnegative 2-D PSF in pixel order.")
            kernel = normalize_psf(raw)
            py, px = (v // 2 for v in kernel.shape)
        scale = factor(image.y_units, image.x_units, image.conversion_context)
        cx, cy = image.x_centers, image.y_centers
        x, dx, wx = _axis(cx, image.x_edges, px, 1.0, sampling)
        y, dy, wy = _axis(cy, image.y_edges, py, scale, sampling)
        return cls(
            x, y, dx, dy, kernel, order, surface_brightness, np.outer(wy, wx), sampling, (cx, cy * scale), (wx, wy)
        )

    @staticmethod
    def covering(grids: list[Grid]) -> Grid:
        """Take enough exterior pixels for every registered response."""
        widest = max(grids, key=lambda g: len(g.x))
        tallest = max(grids, key=lambda g: len(g.y))
        return replace(widest, y=tallest.y, dy=tallest.dy, kernel=None, response=None)

    def gaussian(self, x0: float, y0: float, sigma: float, q: float, pa: float) -> np.ndarray:
        def edges(axis: np.ndarray, widths: np.ndarray, offset: float) -> np.ndarray:
            half = widths * (-0.5 if axis[-1] < axis[0] else 0.5)
            return np.r_[axis - half, axis[-1] + half[-1]] - offset

        x, y = edges(self.x, self.dx, x0), edges(self.y, self.dy, y0)
        return gaussian_pixels(x, y, sigma, q, pa)

    def sample(
        self,
        density: Callable[..., np.ndarray] | None,
        profile: str,
        pars: dict[str, float],
        modes: Modes,
        source: Law | None = None,
    ) -> np.ndarray:
        x0, y0 = pars["x0"], pars["y0"]
        if density is None:
            values = np.outer(_linear_weights(self.y, self.dy, y0), _linear_weights(self.x, self.dx, x0))
        else:
            assert source is not None
            values = self._integrate(density, self.x - x0, self.y - y0, profile, pars, modes, source)
        return values

    def observe(self, source: np.ndarray, *, derivative: bool = False) -> np.ndarray:
        """Select the source support for this band before detector convolution."""
        ny, nx = len(self.y), len(self.x)
        i, j = (source.shape[0] - ny) // 2, (source.shape[1] - nx) // 2
        values = source[i : i + ny, j : j + nx]
        if not np.all(np.isfinite(values)):
            raise ValueError("The rendered component contains nonfinite pixels.")
        if self.kernel is not None:
            # The selection belongs to the likelihood, never to this response.
            if derivative:
                # A tangent may change sign. There is no positivity correction.
                values = (
                    self.response(values)
                    if self.response is not None
                    else convolve_psf(values, self.kernel, mode="valid", normalize=False, method="direct")
                )
            else:
                values = _positive_valid(values, self.kernel, self.response)
        if self.psf_oversample > 1:
            # Templates are integrated fluxes. Average per physical area only
            # after the fine response has been collected in detector pixels.
            n, (rows, cols) = self.psf_oversample, self.area.shape
            values = values.reshape(rows, n, cols, n).sum(axis=(1, 3))
        return values / self.area if self.surface_brightness else values

    def _integrate(
        self,
        density: Callable[..., np.ndarray],
        x: np.ndarray,
        y: np.ndarray,
        profile: str,
        pars: dict[str, float],
        modes: Modes,
        source: Law,
    ) -> np.ndarray:
        z, w = rule(self.order)
        xx = (x[:, None] + self.dx[:, None] * z).reshape(-1)
        rows = max(1, 262144 // (len(xx) * self.order))
        flux = np.empty((len(y), len(x)))
        for start in range(0, len(y), rows):
            block = slice(start, start + rows)
            yy = (y[block, None] + self.dy[block, None] * z).reshape(-1, 1)
            values = density(xx, yy).reshape(-1, self.order, len(x), self.order)
            flux[block] = np.einsum("ijkl,j,l->ik", values, w, w)

        polar = refine(flux, density, x, y, self.dx, self.dy, self.order, profile, pars, modes, source)
        flux *= self.dx * self.dy[:, None]
        if not polar and profile not in ("gaussian", "ring", "ferrers", "lens"):
            i, j = np.nonzero((abs(y[:, None]) <= 1.05 * self.dy[:, None]) & (abs(x) <= 1.05 * self.dx))
            slope = pars["gamma"] if profile == "core_sersic" else 0.0
            if len(i):
                args = (x[j], y[i], self.dx[j], self.dy[i])
                if source.enclosed is not None:
                    flux[i, j] = central_pixels(source, *args, pars, self.order, modes)
                else:
                    flux[i, j] = _triangles(density, *args, self.order, slope)
        return flux
