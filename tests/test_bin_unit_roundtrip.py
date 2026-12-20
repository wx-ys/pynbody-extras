"""Portable measurements retain the full numeric scale of pynbody units."""

import json

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ValueCodec


def portable(value):
    codec = ValueCodec(portable_only=True, compress_arrays=True)
    return codec.decode(json.loads(json.dumps(codec.encode(value))))


@pytest.mark.parametrize(
    "text", ["1.23456789123 Msol h^-1", "3.085678e24 cm a h^-1", "1.0000000000000002", "0.9876543212345 km s^-1 a^1/2"]
)
def test_codec_keeps_nontrivial_unit_scales_and_distinguishes_close_values(text):
    value = SimArray([3.0, 5.0], text)
    saved = portable(value)
    assert float(saved.units) == float(value.units)
    assert saved.units.ratio(value.units) == pytest.approx(1, rel=2e-15)
    alternate = SimArray(value.copy(), str(value.units))
    assert ValueCodec().content_hash(value) != ValueCodec().content_hash(alternate)


@pytest.mark.parametrize("text", ["Msol", "kpc km s^-1", "1", "1e10 Msol", "km s^-1 a^1/2"])
def test_codec_retains_the_existing_label_for_exactly_represented_scales(text):
    array = SimArray([1], text)
    codec = ValueCodec(portable_only=True)
    payload = codec.encode(array)
    assert payload["units"] == str(array.units)
    assert codec.encode(codec.decode(payload)) == payload


@pytest.mark.parametrize("array", [False, True])
def test_recipe_distinguishes_close_unit_scales_and_reconstructs_the_active_bounds(array):
    def recipe(scale):
        unit = units.Unit(f"{scale} kpc")
        limit = SimArray(1.0, unit) if array else unit
        return Bin1D("x", 0, limit, 1).select("count")

    sim = pynbody.new(star=1)
    sim["pos"].units = "kpc"
    sim["x"][:] = 1.23456
    narrow, wide = recipe(1.23455), recipe(1.23457)
    assert narrow.signature_key != wide.signature_key
    for job, expected in ((narrow, 0), (wide, 1)):
        assert job(sim)["count"][0] == expected
        assert CalculatorBase.from_key(job.signature_key)(sim)["count"][0] == expected


def test_selected_and_archived_columns_keep_accurate_physical_edges_and_image_units():
    sim = pynbody.new(star=4)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "1.23456789123 kpc a h^-1"
    sim["mass"].units = "1.23456789123 Msol h^-1"
    sim["x"][:] = [0.5, 0.5, 1.5, 1.5]
    sim["y"][:] = [0.5, 1.5, 0.5, 1.5]
    sim["mass"][:] = [1, 2, 3, 4]
    x = Bin1D("x", edges=[0, 1, 2], units=sim["pos"].units)
    xy = x @ Bin1D("y", edges=[0, 1, 2])
    ctx = sim.conversion_context()
    grid = xy(sim)
    field = grid["mass.sum"]
    expected = grid.axes[0].edges.in_units("kpc", **ctx)
    for selected in (grid.select("mass.sum"), xy.select("mass.sum")(sim), portable(grid)):
        np.testing.assert_allclose(selected.axes[0].edges.in_units("kpc", **ctx), expected, rtol=2e-15)
        assert units.Unit(selected.axes[0].units).ratio(sim["pos"].units) == pytest.approx(1, rel=2e-15)
        np.testing.assert_allclose(selected["mass.sum"].in_units("Msol"), field.in_units("Msol"), rtol=2e-15)
    for image in (portable(field.image), portable(field).image):
        for axis_unit in (image.x_units, image.y_units):
            assert units.Unit(axis_unit).ratio(sim["pos"].units) == pytest.approx(1, rel=2e-15)
        assert units.Unit(image.units).ratio(sim["mass"].units) == pytest.approx(1, rel=2e-15)


def test_gadget3_detached_kinematic_edges_match_live_positions(subfind):
    halo = subfind.halos()[0]
    with pynbody.transformation.GenericTranslation(halo, "pos", -halo["pos"].mean(axis=0)):
        grid = (Bin1D("x", nbins=4) @ Bin1D("y", nbins=4))(halo)
        expected = grid.axes[0].edges.in_units("kpc", **halo.conversion_context())
        np.testing.assert_allclose(grid.kinematics().x_edges, expected, rtol=1e-7)
