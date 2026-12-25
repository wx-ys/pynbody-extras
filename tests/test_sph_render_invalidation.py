"""A directly constructed SPH view must follow the same grid changes as a cached one."""

import gc
import io
import pickle
import weakref

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate.bins import Bin1D, SphRender


@pytest.fixture
def plane():
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[0.4, 0.3, 0], [1.4, 0.2, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    sim["smooth"] = SimArray([0.4, 0.4], "kpc")
    return (Bin1D("x", 0, 2, 2) @ Bin1D("y", 0, 1, 1))(sim)


@pytest.mark.parametrize("restore", [False, True])
def test_held_render_tracks_inherited_measure_and_density(plane, restore):
    child = plane.star
    view = SphRender(child)
    if restore:
        # Keep the live grid (and its snapshot's locks) out of the pickle.
        buffer = io.BytesIO()
        writer = pickle.Pickler(buffer)
        writer.persistent_id = lambda value: "grid" if value is child else None
        writer.dump(view)
        buffer.seek(0)
        reader = pickle.Unpickler(buffer)
        reader.persistent_load = lambda ref: child
        view = reader.load()
    np.testing.assert_allclose(view["measure"].in_units("kpc^2"), 1)
    density = view["mass.density"].in_units("Msol kpc^-2")
    assert np.all(density > 0)
    plane.axes.set_measure_type("x", "annulus")
    volume = np.pi * np.array([[1], [3]])
    np.testing.assert_allclose(view["measure"].in_units("kpc^3"), volume)
    np.testing.assert_allclose(view["mass.density"].in_units("Msol kpc^-3"), np.asarray(density) / volume)


def test_grid_does_not_retain_a_direct_render(plane):
    view = SphRender(plane)
    view["mass.density"]
    reference = weakref.ref(view)
    del view
    gc.collect()
    assert reference() is None
    assert plane.sph_render is plane.sph_render
