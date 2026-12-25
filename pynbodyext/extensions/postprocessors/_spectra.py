"""Fourier shell axes shared by scalar and velocity spectra."""

from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar


def _k_axis(k_edges: Any, frequency: list[np.ndarray]) -> BinAxis:
    if k_edges is None:
        dk = min((abs(k[1]) for k in frequency if len(k) > 1), default=1.0)
        kmax = np.linalg.norm([np.abs(k).max() for k in frequency])
        # A very thin dimension can place adjacent modes many millions
        # of fundamental steps apart. Bound the number of default shells.
        dk = max(dk, kmax / max(map(len, frequency)))
        edges = np.arange(int(kmax / dk) + 2) * dk
    else:
        if isinstance(k_edges, (tuple, list)):
            k_edges = [_scalar(edge, "kpc^-1", "k_edges") for edge in k_edges]
        elif units.has_unit(k_edges):
            k_edges = k_edges.in_units("kpc^-1")
        edges = _boundaries(k_edges, "k_edges")
        if len(edges) < 2 or edges[0] < 0:
            raise ValueError("Supply at least two nonnegative k_edges.")
    return BinAxis("k", "k", edges[:-1], edges[1:])
