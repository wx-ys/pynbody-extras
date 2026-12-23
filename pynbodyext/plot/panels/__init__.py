"""Build Matplotlib panels from scalar and pre-coloured images."""

from pynbodyext.imaging.image import RGBImage

from .colorbars import colorbar
from .layers import Panel
from .layout import PanelGrid, draw
from .partition import Partition, partition

__all__ = ["Panel", "PanelGrid", "Partition", "RGBImage", "colorbar", "draw", "partition"]
