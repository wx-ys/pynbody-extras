"""Build Matplotlib panels from measured scalar images."""

from .colorbars import colorbar
from .layers import Panel
from .layout import PanelGrid, draw
from .partition import Partition, partition

__all__ = ["Panel", "PanelGrid", "Partition", "colorbar", "draw", "partition"]
