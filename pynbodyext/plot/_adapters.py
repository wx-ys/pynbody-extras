"""Matplotlib entry points for explicit display requests from imaging."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from matplotlib.colors import to_rgb

from .image import cmaps as cmaps, display as display
from .image.compose import ComposeOps as ComposeOps

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.image import AxesImage

    from pynbodyext.imaging.volume import RenderResult


def named_color(name: str) -> tuple[float, float, float]:
    """Resolve a Matplotlib colour name as an RGB triple."""
    return to_rgb(name)


def draw_frame(
    frame: RenderResult, ax: Axes | None, *, white: float, softening: float | None, **kwargs: Any
) -> AxesImage:
    """Show display intensities on the original camera extent."""
    if ax is None:
        from matplotlib import pyplot as plt

        ax = plt.gca()
    x, y = frame.camera.edges
    extent = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
    return ax.imshow(frame.to_rgb(white=white, softening=softening), origin="lower", extent=extent, **kwargs)
