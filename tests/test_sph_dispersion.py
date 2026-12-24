"""SPH velocity dispersion uses the local velocity origin of each cell."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.sph import kernels

from pynbodyext.calculate import Bin1D


def particles(x, velocities):
    sim = pynbody.new(dm=len(x))
    pos = np.full((len(x), 3), 0.5)
    pos[:, 0] = x
    sim["pos"] = SimArray(pos, "kpc")
    sim["vz"] = SimArray(velocities, "km s**-1")
    sim["mass"] = SimArray(np.ones(len(x)), "Msol")
    sim["smooth"] = SimArray(np.full(len(x), 0.4), "kpc")
    return sim


def axis(name, size):
    return Bin1D(name, vmin=0.0, vmax=float(size), nbins=size, alias=name)


@pytest.mark.parametrize("numpy_only", [False, True])
def test_dispersion_centres_each_cell_across_slabs(monkeypatch, numpy_only):
    from pynbodyext.calculate.bins._sph import scatter as _sph_scatter

    if numpy_only:
        monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: None)
    sim = particles([1.5, 1.5, 33.5, 33.5, 34.5], [1e12, 1e12 + 2, -1e12, -1e12 + 4, 5e11])
    sim["mass"][:] = [1, 3, 1, 3, 0]
    view = (axis("x", 35) @ axis("y", 3))(sim).sph_render
    measured = view["vz.disp@mass"]
    expected = np.full((35, 3), np.nan)
    expected[1, 0] = np.sqrt(3) / 2
    expected[33, 0] = np.sqrt(3)
    np.testing.assert_allclose(np.asarray(measured), expected, rtol=1e-12)
    assert measured.units == sim["vz"].units
    assert view["vz.disp@mass"] is measured
    expected[1, 0], expected[33, 0], expected[34, 0] = 1, 2, 0
    np.testing.assert_allclose(np.asarray(view["vz.dispersion"]), expected, rtol=1e-12)


def test_dispersion_uses_periodic_kernel_weights_and_smoothing_floor():
    sim = particles([0.25, 3.5], [-1e10, 1e10 + 3])
    sim.properties["boxsize"] = 4.0
    x = Bin1D("x", vmin=-0.5, vmax=3.5, nbins=4, alias="x")
    bins = (axis("y", 2) @ x)(sim)
    kernel = kernels.CubicSplineKernel().projection()
    table = np.asarray(kernel.get_samples(), dtype=float)
    # At x=0 the particles are 0.25 and 0.5 kpc away after wrapping.
    index = (len(table) * (np.array([0.25, 0.5]) / (2 * 0.5)) ** 2).astype(int)
    w1, w2 = table[index]
    expected = 3 * np.sqrt(w1 * w2) / (w1 + w2)
    for wrap, answer in ((True, expected), (False, 0)):
        view = bins.sph_render(kernel="CubicSpline", smooth_floor=0.5, wrap=wrap)
        assert np.asarray(view["vz.abs.disp"])[0, 0] == pytest.approx(answer, abs=1e-12)


def test_volume_dispersion_keeps_cyclic_axis_order():
    sim = particles([3.5, 3.5], [11.0, 15.0])
    sim["z"][:] = 2.5
    bins = (axis("z", 4) @ axis("x", 5) @ axis("y", 3))(sim)
    expected = np.full((4, 5, 3), np.nan)
    expected[2, 3, 0] = 2.0
    np.testing.assert_allclose(np.asarray(bins.sph_render["vz.disp"]), expected)


def test_dispersion_can_project_along_x():
    sim = particles([0.5, 3.5], [13.0, 15.0])
    bins = (axis("y", 2) @ axis("z", 3))(sim)
    expected = np.full((2, 3), np.nan)
    expected[0, 0] = 1.0
    np.testing.assert_allclose(np.asarray(bins.sph_render["vz.disp"]), expected)


def test_scattered_statistics_have_no_value_when_all_kernels_miss_the_grid():
    sim = particles([100.0], [1e10])
    view = (axis("x", 2) @ axis("y", 3))(sim).sph_render
    for key in ("vz.disp", "vz.median"):
        assert np.isnan(np.asarray(view[key])).all()


def test_zero_kernel_pairs_do_not_enter_the_squared_deviations():
    # The support boxes overlap but the two populated cell centres each
    # receive just one sample. A residual against a dummy zero would overflow.
    sim = particles([0.5, 1.5], [1e200, -1e200])
    view = (axis("x", 2) @ axis("y", 3))(sim).sph_render
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(np.asarray(view["vz.disp"])[:, 0], [0.0, 0.0])


@pytest.mark.parametrize("key", ["vel.disp", "vz.disp@vel"])
def test_dispersion_requires_scalar_particle_samples(key):
    sim = particles([0.5, 0.5], [500.0, 500.1])
    view = (axis("x", 2) @ axis("y", 3))(sim).sph_render
    with pytest.raises(ValueError, match="scalar"):
        view[key]


def test_dense_dispersion_reduces_whole_rows_in_smaller_slabs(monkeypatch):
    from pynbodyext.calculate.bins import sph_render

    sizes = []
    build = sph_render.pairs_for_slab

    def count_pairs(*args, **kwargs):
        pairs = build(*args, **kwargs)
        sizes.append(len(pairs[0]))
        return pairs

    monkeypatch.setattr(sph_render, "pairs_for_slab", count_pairs)
    monkeypatch.setattr(sph_render, "_PAIR_BUDGET", 24)
    sim = particles(np.repeat(np.arange(6) + 0.5, 2), [500.0, 500.1] * 6)
    view = (axis("x", 6) @ axis("y", 3))(sim).sph_render
    np.testing.assert_allclose(np.asarray(view["vz.disp"])[:, 0], 0.05, rtol=1e-12)
    assert max(sizes) <= 24
