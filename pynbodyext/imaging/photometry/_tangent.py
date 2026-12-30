"""Shape derivatives for well sampled, undeformed elliptical light profiles."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import digamma, gammaincinv

from ._profiles import law
from ._quadrature import rule
from ._sampling import inner_cells, resolved_ellipse

if TYPE_CHECKING:
    from ._grid import Grid
    from ._model import Component

# The tuple contains a scaled step and the geometry at the two endpoints.
Stencil = tuple[float, dict[str, float], dict[str, float]]


def _resolved(grid: Grid, coords: dict[str, float]) -> bool:
    q, angle = coords["q"], np.deg2rad(coords["pa"])
    c, s = np.cos(angle), np.sin(angle)
    span = max(grid.dx.max() * np.hypot(c, s / q), grid.dy.max() * np.hypot(s, c / q))
    return resolved_ellipse(span, coords["h"] if "h" in coords else coords["re"], q, coords.get("n", 1.0))


def _central(grid: Grid, part: Component, stencils: dict[int, Stencil], output: dict[int, np.ndarray]) -> None:
    """Use the original nested quadrature and angular cusp integral near the centre."""
    # Include the union of both resampled regions, including threshold crossings.
    for i, (step, left, right) in stencils.items():
        cols = inner_cells(grid.x - left["x0"], grid.dx) | inner_cells(grid.x - right["x0"], grid.dx)
        rows = inner_cells(grid.y - left["y0"], grid.dy) | inner_cells(grid.y - right["y0"], grid.dy)
        if rows.any() and cols.any():
            centre = replace(grid, x=grid.x[cols], y=grid.y[rows], dx=grid.dx[cols], dy=grid.dy[rows])
            output[i][np.ix_(rows, cols)] = (part.template(centre, right) - part.template(centre, left)) / step


def ellipse(
    grid: Grid,
    part: Component,
    coords: dict[str, float],
    parameters: dict[str, int],
    scales: np.ndarray,
    stencils: dict[int, Stencil],
) -> dict[int, np.ndarray] | None:
    """Integrate derivatives on the actual Gauss nodes for regular outer pixels.

    For z = b_n (r / re) ** (1/n) use d log I / d log r = -z / n.
    The normalized first radial moment and its derivatives enter all flux
    templates. The exponential case has n = b = 1 with h in place of re.
    """
    if (
        part.profile not in ("exponential", "sersic")
        or part.modes
        or part.custom is not None
        or "boxiness" in coords
        or len(stencils) < 2
        or len(grid.x) * len(grid.y) < 8192
        or not _resolved(grid, coords)
        or not all(_resolved(grid, a) and _resolved(grid, b) for _, a, b in stencils.values())
    ):
        return None
    q, angle = coords["q"], np.deg2rad(coords["pa"])
    c, s = np.cos(angle), np.sin(angle)
    n = coords.get("n", 1.0)
    length = "h" if part.profile == "exponential" else "re"
    size = coords[length]
    b = 1.0 if length == "h" else gammaincinv(2 * n, 0.5)
    source = law(part.profile, {k: coords[k] for k in part.shape}, part.custom)
    norm = 2 * np.pi * q * source.moment
    if "n" in parameters:
        # Only the scalar derivative of the half-light constant is numerical.
        h = np.cbrt(np.finfo(float).eps) * n
        dlogb = (gammaincinv(2 * (n + h), 0.5) - gammaincinv(2 * (n - h), 0.5)) / (2 * h * b)
        dnorm = 2 * np.log(b) + 2 * n * dlogb - 1 / n - 2 * digamma(2 * n)
    nodes, w = rule(grid.order)
    dx = (grid.x[:, None] - coords["x0"] + grid.dx[:, None] * nodes).ravel()
    batch = max(1, 65536 // (len(dx) * grid.order))
    output = {i: np.zeros((len(grid.y), len(grid.x))) for i in stencils}
    for start in range(0, len(grid.y), batch):
        rows = slice(start, start + batch)
        dy = (grid.y[rows, None] - coords["y0"] + grid.dy[rows, None] * nodes).reshape(-1, 1)
        u, v = c * dx + s * dy, (c * dy - s * dx) / q
        r2 = u * u + v * v
        # Exact coincidences lie inside the patch replaced below.
        r2[r2 == 0] = 1.0
        radius = np.sqrt(r2) / size
        z = radius if length == "h" else b * radius ** (1 / n)
        density = np.exp(-z) / norm
        slope = density * z / (n * r2)
        area = grid.dx * grid.dy[rows, None]

        for key, index in parameters.items():
            if key == "x0":
                values = slope * (c * u - s * v / q)
            elif key == "y0":
                values = slope * (s * u + c * v / q)
            elif key == "q":
                values = (slope * v * v - density) / q
            elif key == "pa":
                values = slope * u * v * ((1 / q - q) * np.pi / 180)
            elif key == length:
                values = density * (z / n - 2) / size
            else:
                assert key == "n"
                values = density * (dnorm - z * (dlogb - np.log(radius) / n**2))
            block = values.reshape(-1, grid.order, len(grid.x), grid.order)
            output[index][rows] += scales[index] * area * np.einsum("ijkl,j,l->ik", block, w, w)
    _central(grid, part, stencils, output)
    return output
