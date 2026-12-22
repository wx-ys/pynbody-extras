"""Volume imports retain Cartesian geometry, physical units and masked samples."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.calculate.store.codec import ValueCodec


def test_named_fields_detach_and_align():
    edges = (SimArray([0, 500, 2500], "pc"), np.arange(4.0), np.arange(5.0))
    raw = np.arange(24).reshape(2, 3, 4)
    mask = raw == 10
    temp = np.ma.array(SimArray(raw + 1, "K"), mask=raw == 4)
    grid = VolumeData.from_arrays(
        {"rho": raw, "temp": temp},
        axes=("z", "x", "y"),
        edges=edges,
        units={"rho": "Msol kpc^-3"},
        mask={"temp": mask},
        include_rightmost=(False, True, True),
        periodic=True,
    )
    edges[1][:] = 0
    raw[:] = 0
    temp[:] = 0
    codec = ValueCodec(portable_only=True)
    copy = codec.decode(codec.encode(grid))
    assert isinstance(copy, VolumeData)
    assert copy.periodic and copy.axes == ("z", "x", "y")
    assert copy.include_rightmost == (False, True, True)
    np.testing.assert_array_equal(copy.edges[0].in_units("kpc"), [0, 0.5, 2.5])
    np.testing.assert_array_equal(copy.edges[1], np.arange(4))
    np.testing.assert_array_equal(copy["rho"].in_units("Msol kpc^-3"), np.arange(24).reshape(raw.shape))
    assert copy["temp"].units.ratio("K") == 1
    assert np.isnan(copy["temp"].ravel()[[4, 10]]).all()
    assert copy["temp"][0, 0, 0] == 1
    assert copy.slice("z", 0, field="temp").shape == (4, 3)


def test_cosmological_context_and_mask_container():
    sim = pynbody.new(gas=8)
    sim.properties.update(a=0.5, h=0.25)
    sim["mass"] = SimArray(np.ones(8), "Msol h^-1")
    raw = sim["mass"].reshape((2, 2, 2))
    edges = tuple(np.ma.array(SimArray([0, 500, 1000], "pc"), mask=False) for _ in range(3))
    grid = VolumeData.from_arrays(raw, edges=edges)
    assert grid["values"].sim is None
    np.testing.assert_allclose(grid["values"].in_units("Msol"), 4)
    np.testing.assert_allclose(grid.edges[0], [0, 0.5, 1])
    with pytest.raises(pynbody.units.UnitsException):
        VolumeData.from_arrays(raw, edges=edges, units="pc")


def test_bad_geometry_and_field_metadata_rejected():
    a = np.ones((2, 2, 2))
    edges = (np.arange(3),) * 3
    for params in (
        {"axes": "xyx"},
        {"axes": "xyzq"},
        {"include_rightmost": (True,) * 2},
        {"include_rightmost": (1, True, True)},
        {"periodic": "yes"},
        {"mask": a},
        {"mask": np.zeros(2, bool)},
        {"units": {"other": "1"}},
        {"mask": {"other": a > 0}},
    ):
        with pytest.raises((TypeError, ValueError)):
            VolumeData.from_arrays(a, edges=edges, **params)
    for invalid in (
        edges[:2],
        (*edges[:2], [0, 1]),
        (*edges[:2], [0, 1, 1]),
        (*edges[:2], [0, 1, np.inf]),
        (*edges[:2], np.ma.array([0, 1, 2], mask=[1, 0, 0])),
    ):
        with pytest.raises(ValueError):
            VolumeData.from_arrays(a, edges=invalid)
    for fields in ({}, {"axes": a}, {"not valid": a}, {"rho": a, "temp": a[:1]}, np.ones(8), a.astype(complex)):
        with pytest.raises((TypeError, ValueError)):
            VolumeData.from_arrays(fields, edges=edges)
