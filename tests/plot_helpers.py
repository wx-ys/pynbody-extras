"""Opt-in pyplot cleanup and deterministic bins for image tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    import pynbody


@pytest.fixture
def close_figures():
    """Close only the figures opened during this test."""
    import matplotlib.pyplot as plt

    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


def make_sim(n: int = 400, *, seed: int = 2) -> pynbody.SimSnap:
    import pynbody

    rng = np.random.default_rng(seed)
    sim = pynbody.new(dm=n)
    sim["r"] = rng.uniform(1.0, 50.0, n)
    sim["K"] = rng.uniform(0.0, 5000.0, n)
    sim["mass"] = rng.uniform(0.5, 2.0, n)
    return sim


def make_bins(sim: pynbody.SimSnap, *, x_nbins: int = 4, y_nbins: int = 7, x_mode: str = "linear"):
    """A 2-D binning whose two axes deliberately differ in bin count and units."""
    from pynbodyext.calculate import Bin1D

    x_axis = Bin1D("r", vmin=1.0, vmax=50.0, nbins=x_nbins, alias="X", mode=x_mode, units="kpc")
    y_axis = Bin1D("K", vmin=0.0, vmax=5000.0, nbins=y_nbins, alias="Y", units="K")
    return (x_axis @ y_axis)(sim)
