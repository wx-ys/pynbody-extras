"""Membership cannot be applied to particles from a different transformation frame."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.filters import HighPass


@pytest.fixture
def grid():
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0.4, 0.3, 0], [1.4, 0.2, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    sim["smooth"] = SimArray([0.4, 0.4], "kpc")
    return (Bin1D("x", 0, 2, 2) @ Bin1D("y", 0, 1, 1))(sim)


def test_held_cell_accessor_checks_frame_at_access(grid):
    cells = grid.particles_at_bin
    with grid.sim.translate([1.0, 0, 0]):
        for selector in (0, (0, 0), slice(0, 0)):
            with pytest.raises(ValueError, match="frame"):
                _ = cells[selector]
    np.testing.assert_allclose(cells[0]["x"], [0.4])


def test_existing_subgrid_columns_survive_but_new_filters_cannot_run(grid, monkeypatch):
    selector = HighPass("x", 1.0)
    gas = grid.gas["x.sum"]
    selected = grid[selector]["x.sum"]
    saved = grid.gas.select("x.sum")

    def forbidden(*args):
        pytest.fail("A new filter read the particles before checking their frame")

    monkeypatch.setattr(HighPass, "calculate", forbidden)
    monkeypatch.setattr(pynbody.filt.HighPass, "where", forbidden)
    with grid.sim.translate([1.0, 0, 0]):
        np.testing.assert_array_equal(grid.gas["x.sum"], gas)
        np.testing.assert_array_equal(grid[selector]["x.sum"], selected)
        np.testing.assert_array_equal(saved["x.sum"], gas)
        for key in (HighPass("x", 0.5), pynbody.filt.HighPass("x", 0.5), np.array([True, False])):
            with pytest.raises(ValueError, match="frame"):
                _ = grid[key]
        with pytest.raises(ValueError, match="frame"):
            _ = grid.gas["x.mean"]


@pytest.mark.parametrize("sampling", ["center", "pynbody"])
def test_sph_checks_new_reads_even_with_cached_geometry(grid, sampling):
    view = grid.sph_render(sampling=sampling)
    mass = view["mass.sum"].copy()
    with grid.sim.translate([1.0, 0, 0]):
        np.testing.assert_array_equal(view["mass.sum"], mass)
        np.testing.assert_array_equal(view.stat("mass", "sum"), mass)
        np.testing.assert_allclose(view["mass.density"], mass / grid["measure"])
        with pytest.raises(ValueError, match="frame"):
            _ = view.query("mass.sum", "x.mean")
        with pytest.raises(ValueError, match="frame"):
            _ = view.stat("missing", "mean")
        with pytest.raises(ValueError, match="frame"):
            _ = view(wrap=False)["count"]
    assert view["x.mean"].shape == grid.shape_bins
