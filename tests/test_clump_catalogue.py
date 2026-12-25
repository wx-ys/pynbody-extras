"""Physical summaries, membership provenance and cuts on established clump trees."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    ClumpCatalogue,
    GridClumpCatalogue,
    GridClumps,
    JeansAnalysis,
    ParticleClumps,
    ParticleDeposit,
    SelfBinding,
    clump_tree,
    grid_clump_catalogue,
    grid_clumps,
)


@pytest.fixture
def clouds():
    sim = pynbody.new(gas=4)
    sim["pos"].units = "pc"
    sim["vel"].units = "m s^-1"
    sim["x"][:] = [0, 1000, 2000, 3000]
    sim["vy"][:] = [0, 0, 1000, 5000]
    sim["mass"] = SimArray([2.0, 1.0, 3.0, 4.0], "Msol")
    sim["rho"] = SimArray([9.0, 1.0, 8.0, 7.0], "Msol kpc^-3")
    sim["temp"] = SimArray([10.0, 20.0, 30.0, 40.0], "K")
    sim["cs"] = SimArray([0.0, 0.0, 10.0, 10.0], "km s^-1")
    return sim


def test_particles_keep_original_ids_weights_and_reasons_on_replay(clouds):
    source = ParticleClumps("1.1 kpc", density_thresholds=[1, 6, 8], min_particles=1)
    jeans = JeansAnalysis(Bin1D("r", edges=[0, 2000, 4000]))
    catalogue = ClumpCatalogue(
        source=source, jeans=jeans, min_mass="2.5 Msol", leaves_only=True, max_unresolved_mass_fraction=0.5
    )
    pipeline = Pipeline({"groups": source, "jeans": jeans, "table": catalogue})
    codec = ValueCodec(portable_only=True)
    output = codec.decode(codec.encode(CalculatorBase.from_key(pipeline.signature_key)(clouds)))
    data = output["table"]
    tree = clump_tree(output["groups"])
    np.testing.assert_array_equal(data["id"], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(data["parent"], [0, 1, 1, 2, 3])
    np.testing.assert_array_equal(data["level"], [0, 1, 1, 2, 2])
    np.testing.assert_array_equal(data["is_leaf"], [False, False, False, True, True])
    np.testing.assert_array_equal(data["mass"], [10, 2, 7, 2, 3])
    np.testing.assert_allclose(data["peak_position"][:, 0], [0, 0, 2, 0, 2])
    np.testing.assert_allclose(data["center"][:, 0], [1.9, 0, 18 / 7, 0, 2])
    np.testing.assert_allclose(data["parent_distance"], [np.nan, 1.9, 18 / 7 - 1.9, 0, 4 / 7])
    np.testing.assert_allclose(data["unresolved_mass_fraction"], [0.3, 1, 0, 1, 0])
    np.testing.assert_array_equal(data["selected"], [False, False, False, False, True])
    assert data["selected_count"] == 1
    assert set(data["reasons"][1]) == {"not_leaf", "min_mass", "max_unresolved_mass_fraction"}
    assert not data["reasons"][4]
    for i, group in enumerate(data["id"]):
        rows = tree.mask(group)
        mass = np.asarray(clouds["mass"])[rows]
        volume = mass / np.asarray(clouds["rho"])[rows]
        jeans_mass = np.asarray(output["jeans"]["jeans_mass"])[rows]
        np.testing.assert_allclose(data["jeans_mass"][i], np.average(jeans_mass, weights=mass))
        np.testing.assert_allclose(data["volume_weighted_jeans_mass"][i], np.average(jeans_mass, weights=volume))
        np.testing.assert_allclose(data["volume"][i], volume.sum())
        np.testing.assert_allclose(data["effective_radius"][i], np.cbrt(3 * volume.sum() / (4 * np.pi)))
        np.testing.assert_allclose(data["temperature"][i], np.average(np.asarray(clouds["temp"])[rows], weights=mass))
    np.testing.assert_allclose(data["velocity"][2], [0, 23 / 7, 0])
    np.testing.assert_allclose(data["velocity_dispersion"][2], 4 * np.sqrt(12) / 7)
    np.testing.assert_allclose(data["angular_momentum"][2], [0, 0, 48 / 7])
    assert data["angular_momentum"].units.ratio("Msol kpc km s^-1") == 1
    assert data["velocity_dispersion"].units.ratio("km s^-1") == 1


def test_periodic_unwrap_in_native_units_and_unchanged_input(clouds):
    clouds["x"][:] = [9800, 100, 5000, 5300]
    before = clouds["pos"].copy()
    source = ParticleClumps(350, box_size="10 kpc")
    np.testing.assert_allclose(source(clouds)["box_size"].in_units("kpc"), 10.0)
    data = CalculatorBase.from_key(ClumpCatalogue(source).signature_key)(clouds)
    np.testing.assert_allclose(data["center"][:, 0], [9.9, 36.2 / 7])
    np.testing.assert_allclose(data["peak_position"][:, 0], [9.8, 5])
    np.testing.assert_array_equal(clouds["pos"], before)


def test_periodic_catalogue_reuses_the_grouping_box(clouds):
    calls = []

    def dynamic_box(sim):
        calls.append(len(sim))
        return 10000.0

    clouds["x"][:] = [9800, 100, 5000, 5300]
    data = ClumpCatalogue(ParticleClumps(350, box_size=dynamic_box))(clouds)
    np.testing.assert_allclose(data["center"][:, 0], [9.9, 36.2 / 7])
    assert calls == [4]


def test_periodic_catalogue_requires_resolved_box(clouds, monkeypatch):
    original = ParticleClumps.calculate

    def incomplete(self, sim, params):
        groups = original(self, sim, params)
        groups.pop("box_size")
        return groups

    monkeypatch.setattr(ParticleClumps, "calculate", incomplete)
    with pytest.raises(ValueError, match="box_size"):
        ClumpCatalogue(ParticleClumps(350, box_size="10 kpc"))(clouds)


def test_bound_catalogue_requires_complete_energy_components(clouds, monkeypatch):
    original = ParticleClumps.calculate

    def incomplete(self, sim, params):
        result = original(self, sim, params)
        result.update(is_bound=result["count"] > 0, total_energy=result["mass"])
        return result

    monkeypatch.setattr(ParticleClumps, "calculate", incomplete)
    with pytest.raises(ValueError, match="energy"):
        ClumpCatalogue(ParticleClumps(350))(clouds)


def test_binding_cuts_and_energy_components_take_existing_result(clouds, monkeypatch):
    require_native()
    clouds["mass"][:] *= 1e8
    clouds["u"] = SimArray([0.0, 0.0, 0.0, 1.0e8], "km^2 s^-2")
    node = ParticleClumps(1100, density_thresholds=[1, 6], min_particles=1, binding=True, thermal_field="u")
    calls = []
    original = SelfBinding.calculate

    def counted(self, sim, params):
        calls.append(len(sim))
        return original(self, sim, params)

    monkeypatch.setattr(SelfBinding, "calculate", counted)
    result = Pipeline({"groups": node, "data": ClumpCatalogue(node, require_bound=True)})(clouds)
    groups, data = result["groups"], result["data"]
    assert calls == list(groups["count"])
    np.testing.assert_array_equal(data["selected"], groups["is_bound"])
    np.testing.assert_array_equal(data["total_energy"], groups["total_energy"])
    for i, group in enumerate(data["id"]):
        expected = SelfBinding(thermal_field="u")(clouds[clump_tree(groups).mask(group)])
        for name in ("potential", "kinetic", "thermal"):
            np.testing.assert_allclose(groups[name + "_energy"][i], expected[name], rtol=1e-10, atol=1e-5)
            np.testing.assert_allclose(data[name + "_energy"][i], expected[name], rtol=1e-10, atol=1e-5)


def test_missing_fields_and_empty_selection_are_explicit():
    sim = pynbody.new(star=2)
    sim["pos"].units = "kpc"
    sim["mass"].units = "Msol"
    sim["mass"][:] = 1
    data = ClumpCatalogue(ParticleClumps(1.0))(sim)
    assert data["selected_count"] == 1
    for key in ["temperature", "peak_position", "velocity_dispersion", "effective_radius", "jeans_mass"]:
        assert np.isnan(data[key]).all()
    no_groups = ClumpCatalogue(ParticleClumps(1.0, min_particles=3))(sim)
    assert no_groups["center"].shape == (0, 3)
    assert not no_groups["selected_count"]


def grid():
    # z, x, y bin order. Cell volumes 1, 2, 1 kpc^3.
    return {
        "axes": ("z", "x", "y"),
        "edges": (
            SimArray([0.0, 1.0], "kpc"),
            SimArray([0.0, 1000.0, 3000.0, 4000.0], "pc"),
            SimArray([1.0, 2.0], "kpc"),
        ),
        "density": SimArray(np.array([[[9.0], [1.0], [9.0]]]), "Msol kpc^-3"),
    }


def test_grid_catalogue_cell_volumes_peak_ties_and_xyz_frame():
    mesh = grid()
    groups = grid_clumps(mesh, [1, 7])
    sound = SimArray(np.array([[[0.0], [10.0], [10.0]]]), "km s^-1")
    data = grid_clump_catalogue(groups, mesh, sound_speed=sound, min_count=2)
    np.testing.assert_array_equal(data["id"], [1, 2, 3])
    np.testing.assert_allclose(data["center"], [[2, 1.5, 0.5], [0.5, 1.5, 0.5], [3.5, 1.5, 0.5]])
    np.testing.assert_allclose(data["peak_position"][0], [0.5, 1.5, 0.5])
    np.testing.assert_allclose(data["volume"], [4, 1, 1])
    np.testing.assert_allclose(data["mass"], [20, 9, 9])
    np.testing.assert_allclose(data["unresolved_mass_fraction"], [9 / 20, 1, 0])
    np.testing.assert_allclose(data["parent_distance"], [np.nan, 1.5, 1.5])
    np.testing.assert_array_equal(data["selected"], [True, False, False])
    assert data["reasons"][2] == ("min_count",)
    assert np.isnan(data["velocity_dispersion"]).all()
    assert "is_bound" not in data


def test_deposition_pipeline_and_detached_catalogue_agree(clouds):
    bins = (
        Bin1D("x", edges=[-500, 500, 1500, 2500, 3500, 4500])
        @ Bin1D("y", edges=[-500, 500])
        @ Bin1D("z", edges=[-500, 500])
    )
    mass = ParticleDeposit(bins)
    vel = ParticleDeposit(bins, "vel", weight_field="mass")
    temp = ParticleDeposit(bins, "temp", weight_field="mass")
    sound = ParticleDeposit(bins, "cs", weight_field="mass")
    parts = Pipeline(
        {
            "grid": mass,
            "velocity": vel,
            "temperature": temp,
            "sound_speed": sound,
            "groups": GridClumps([1, 3], source=mass),
        }
    )
    node = GridClumpCatalogue(source=parts, min_mass="5 Msol")
    replay = CalculatorBase.from_key(node.signature_key)
    data = replay(clouds)
    detached = grid_clump_catalogue(**parts(clouds), min_mass=5.0)
    particle = ClumpCatalogue(ParticleClumps(1100), jeans=JeansAnalysis())(clouds)
    for key in [
        "mass",
        "center",
        "temperature",
        "velocity",
        "velocity_dispersion",
        "angular_momentum",
        "unresolved_mass_fraction",
    ]:
        np.testing.assert_allclose(data[key], detached[key])
        np.testing.assert_allclose(data[key][0], particle[key][0])
    np.testing.assert_allclose(data["volume"], [4, 2])
    np.testing.assert_array_equal(data["selected"], [True, True])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_count": True},
        {"min_mass": -1},
        {"leaves_only": 1},
        {"min_mass": np.nan},
        {"max_unresolved_mass_fraction": 1.1},
        {"max_unresolved_mass_fraction": 0.8},
        {"require_bound": True},
    ],
)
def test_invalid_particle_cuts(clouds, kwargs):
    with pytest.raises(ValueError):
        ClumpCatalogue(ParticleClumps(1100), **kwargs)(clouds)


def test_require_same_view(clouds):
    with pytest.raises(ValueError):
        ClumpCatalogue(ParticleClumps(1100).filter(FamilyFilter("gas")))(clouds)


def test_grid_geometry_and_units_checked():
    mesh = grid()
    groups = grid_clumps(mesh, [1])
    with pytest.raises(ValueError):
        grid_clump_catalogue(groups, mesh, temperature=dict(grid(), edges=mesh["edges"][::-1], values=mesh["density"]))
    with pytest.raises(ValueError):
        grid_clump_catalogue(groups, mesh, velocity=SimArray(np.ones((1, 3, 1)), "km s^-1"))
    with pytest.raises(ValueError):
        grid_clump_catalogue(groups, mesh, temperature=SimArray(np.full((1, 3, 1), np.nan), "K"))
    with pytest.raises(ValueError):
        grid_clump_catalogue(groups, mesh, temperature=np.ones((1, 3, 1)))
    with pytest.raises(ValueError):
        grid_clump_catalogue(groups, mesh, max_unresolved_mass_fraction=1.0)
    with pytest.raises(ValueError):
        grid_clump_catalogue(groups, dict(mesh, density=np.ones((2, 3, 1))))
