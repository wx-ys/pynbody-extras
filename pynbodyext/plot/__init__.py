"""
Plotting helpers for :mod:`pynbodyext`.

- :mod:`pynbodyext.plot.image` — 2-D image post-processing and visualization
  (smoothing, PSF effects, adaptive binning, colour maps, map compositing).
- :mod:`pynbodyext.plot.volume` — project and render Cartesian fields with
  a shared camera and multi-field transfer functions.
- :mod:`pynbodyext.plot.merger_tree` — lay out and draw SubLink progenitors
  by snapshot number.
"""

from . import image

__all__ = ["image"]
