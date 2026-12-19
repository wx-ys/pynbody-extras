"""Image connectivity and particle groups over nested density cuts."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.plot.image import ImageData
from pynbodyext.properties.binding import SelfBinding
from pynbodyext.properties.clumps import ImageClumps, ParticleClumps, segment_image
from pynbodyext.properties.columns import ColumnDensity


@pytest.fixture
def clouds():
    sim = pynbody.new(gas=8)
    sim["pos"].units = "kpc"
    sim["vel"].units = "km s^-1"
    sim["pos"][:, 0] = [0, 1, 2, 3, 4, 9, 9.5, 15]
    sim["mass"] = SimArray(np.arange(1.0, 9.0), "1e8 Msol")
    sim["rho"] = SimArray([8.0, 9.0, 1.0, 5.0, 5.0, 1.0, 2.0, 8.0], "Msol kpc^-3")
    return sim


def test_fof_and_hierarchy_keep_transitive_links_ties_and_input_order(clouds):
    calc = ParticleClumps("1000 pc", density_thresholds=(1.0, "5 Msol kpc^-3", "8e-9 Msol pc^-3"))
    replay = CalculatorBase.from_key(calc.signature_key)
    codec = ValueCodec(portable_only=True)
    groups = codec.decode(codec.encode(replay(clouds)))
    np.testing.assert_allclose(groups["density_thresholds"].in_units("Msol kpc^-3"), [1, 5, 8])
    np.testing.assert_array_equal(
        groups["labels"], [[1, 1, 1, 1, 1, 2, 2, 0], [3, 3, 0, 4, 4, 0, 0, 0], [5, 5, 0, 0, 0, 0, 0, 0]]
    )
    np.testing.assert_array_equal(groups["parent"], [0, 0, 1, 1, 3])
    np.testing.assert_array_equal(groups["level"], [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(groups["count"], [5, 2, 2, 2, 2])
    np.testing.assert_array_equal(groups["is_leaf"], [False, True, False, True, True])
    np.testing.assert_allclose(groups["mass"].in_units("1e8 Msol"), [15, 13, 3, 9, 3])
    assert "is_bound" not in groups


def test_plain_fof_avoids_density_and_uses_minimum_image_when_requested(clouds):
    del clouds["rho"]
    clouds["pos"][7, 0] = -0.5
    before = clouds["pos"].copy()
    groups = ParticleClumps(0.51, box_size="10000 pc")(clouds)
    np.testing.assert_array_equal(groups["labels"], [[1, 0, 0, 0, 0, 1, 1, 1]])
    np.testing.assert_allclose(groups["mass"].in_units("1e8 Msol"), [22])
    np.testing.assert_array_equal(clouds["pos"], before)
    np.testing.assert_array_equal(ParticleClumps(0.51)(clouds)["count"], [2, 2])
    with pytest.raises(ValueError, match="binding"):
        ParticleClumps(1, box_size=10, binding=True)(clouds)


def test_group_binding_reuses_independent_energy_budget(clouds):
    require_native()
    clouds["vel"][5, 1] = 1e4
    clouds["u"] = SimArray(np.ones(len(clouds)), "km^2 s^-2")
    groups = ParticleClumps(1.0, binding=True, softening="100 pc", thermal_field="u")(clouds)
    np.testing.assert_array_equal(groups["is_bound"], [True, False])
    for i in range(2):
        view = clouds[groups["labels"][0] == i + 1]
        expected = SelfBinding(softening="100 pc", thermal_field="u")(view)
        np.testing.assert_allclose(groups["total_energy"][i], expected["total"])
        assert groups["total_energy"].units == expected["total"].units


def test_empty_levels_and_isolated_particles(clouds):
    groups = ParticleClumps(1.0, density_thresholds=[20, 21])(clouds)
    np.testing.assert_array_equal(groups["labels"], np.zeros((2, 8)))
    assert not len(groups["mass"])
    with pytest.warns(UserWarning, match="no particles"):
        groups = ParticleClumps(1.0)(clouds[:0])
    assert groups["labels"].shape == (1, 0)
    lone = ParticleClumps(0.01, min_particles=1)(clouds)
    np.testing.assert_array_equal(lone["labels"], [np.arange(1, 9)])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"linking_length": -1},
        {"min_particles": False},
        {"min_particles": 0},
        {"density_thresholds": [1, 1]},
        {"density_thresholds": [-1]},
        {"box_size": np.inf},
        {"softening": 0.1},
        {"thermal_field": "u"},
    ],
)
def test_invalid_group_inputs(clouds, kwargs):
    with pytest.raises(ValueError):
        ParticleClumps(**{"linking_length": 1.0, **kwargs})(clouds)


def test_image_connectivity_keeps_geometry_and_handles_undefined_morphology():
    image = ImageData(
        [[0.0, 1.0, 2.0, np.nan], [0.0, 2.0, 0.0, 5.0], [0.0, 0.0, 0.0, 0.0]],
        x_edges=[0, 1, 3, 9, 10],
        y_edges=[0, 2, 6, 7],
        x_units="pc",
        y_units="kpc",
        units="Msol",
    )
    before = image.data.copy()
    groups = segment_image(image, "1 Msol", connectivity=4, surface_brightness=True)
    np.testing.assert_array_equal(groups["labels"], [[0, 1, 1, 0], [0, 1, 0, 2], [0, 0, 0, 0]])
    np.testing.assert_array_equal(groups["count"], [3, 1])
    for stat in ("gini", "m20"):
        expected = getattr(image.process.morphology, stat)(mask=groups["labels"] == 1, surface_brightness=True)
        np.testing.assert_allclose(groups[stat], [expected, np.nan])
    np.testing.assert_array_equal(segment_image(image, 1.0, connectivity=8)["count"], [4])
    np.testing.assert_array_equal(segment_image(image, 1.0, connectivity=4, min_pixels=2)["count"], [3])
    np.testing.assert_array_equal(image.data, before)
    assert image.ops == ()
    with pytest.raises(units.UnitsException):
        segment_image(image, "1 km")


def test_empty_and_negative_flux_morphology():
    no_groups = segment_image([[1.0, 2.0]], 3.0)
    assert not len(no_groups["count"])
    groups = segment_image([[-1.0, 0.0, 0.0, 3.0]], -1.0)
    np.testing.assert_allclose(groups["gini"], [5 / 6])
    assert np.isnan(groups["m20"]).all()
    groups = segment_image([[0.0, 0.0]], 0.0)
    assert np.isnan(groups["gini"]).all()
    assert np.isnan(groups["m20"]).all()


def test_unitless_images_preserve_dimensionless_thresholds():
    for data in (ImageData([[1.0, 2.0]]), SimArray([[1.0, 2.0]])):
        groups = segment_image(data, SimArray(1.0, "1"))
        np.testing.assert_array_equal(groups["labels"], [[1, 1]])
        with pytest.raises(units.UnitsException):
            segment_image(data, "1 Msol")


def test_image_processor_replays_on_bins_and_projected_gas_maps(clouds):
    clouds["ion"] = SimArray(np.ones(len(clouds)), "cm^-3")
    grid = Bin1D("x", edges=[0, 4, 8, 12]) @ Bin1D("y", edges=[-1, 1, 2])
    expected = [[1, 1, 1], [0, 0, 0]]
    np.testing.assert_array_equal(segment_image(grid(clouds)["count"], 1)["labels"], expected)
    for source, field, threshold in [(grid, "count", 1.0), (ColumnDensity(grid, "ion"), "column_density", "1 cm^-2")]:
        calc = ImageClumps(threshold, field=field, source=source)
        groups = CalculatorBase.from_key(calc.signature_key)(clouds)
        np.testing.assert_array_equal(groups["labels"], expected)


@pytest.mark.parametrize("options", [{"connectivity": 6}, {"min_pixels": -1}, {"threshold": np.nan}])
def test_invalid_segmentation_options(options):
    with pytest.raises(ValueError):
        segment_image(np.ones((3, 3)), **{"threshold": 1, **options})
