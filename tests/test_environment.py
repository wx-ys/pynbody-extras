"""Satellite gas sampling, galaxy environments and oriented apertures."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import Ellipsoid, FamilyFilter
from pynbodyext.properties import (
    AbundanceProfile,
    CenPos,
    CenterOffset,
    CenVel,
    ChemicalEvolution,
    InertiaTensor,
    NeighbourDensity,
    ParamSum,
    ParticleTrajectories,
    PrincipalAxes,
    SatelliteEnvironment,
    neighbour_density,
    neighbour_environment,
    orbit_environment,
    stripping_pressure,
)


def test_density_reuses_ranked_catalogue_with_distinct_reference_and_depth():
    positions = SimArray([[0, 0, 0], [9, 0, 0], [1, 0, 3], [0, 2, 0]], "Mpc")
    catalogue = neighbour_environment(
        positions,
        [1, 2, 3, 4],
        boxsize=10,
        radius=3,
        orders=(1, 2, 3),
        targets=[0],
        neighbours=[1, 2, 3],
        sightline_axis=2,
        half_depth=1,
    )
    data = neighbour_density(catalogue, k=2, projection="z", mean_density="1 Mpc^-2")
    np.testing.assert_allclose(data["distance"].in_units("Mpc"), [2])
    np.testing.assert_allclose(data["overdensity"], [2 / (4 * np.pi) - 1])
    assert np.isnan(neighbour_density(catalogue, k=3, projection="z")["number_density"][0])
    with pytest.raises(ValueError, match="order"):
        neighbour_density(catalogue, k=4)
    with pytest.raises(ValueError, match="box"):
        neighbour_density(catalogue, k=1, box_size=5)


def test_chemical_profile_preserves_abundance_totals_but_averages_individual_logs(halo):
    gas = halo.gas[:2]
    gas["H"] = np.array([0.7, 0.7])
    gas["Fe"] = np.array([0.0007, 0.007])
    gas["O"] = np.array([0.005, 0.01])
    data = ChemicalEvolution([0, 3], family="gas", solar_fe_h=0.001)(gas)
    budget = AbundanceProfile("Fe", "H")(gas)
    np.testing.assert_allclose(data["iron_mass"], budget["numerator_mass"])
    np.testing.assert_allclose(data["hydrogen_mass"], budget["denominator_mass"])
    np.testing.assert_allclose(data["fe_h"], [0.75])


@pytest.fixture
def halo():
    sim = pynbody.new(gas=4, star=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "g"
    sim.gas["x"][:] = [0, 1, 2, 9]
    sim.gas["vx"][:] = [10, 4, 8, 2]
    sim.star["vx"][:] = 9
    sim["mass"][:] = [1, 3, 5, 1, 2]
    sim.gas["rho"] = SimArray([1, 3, 1, 4], "g cm^-3")
    sim.gas["temp"] = SimArray([1, 2, 4, 6], "1000 K")
    sim["phi"] = SimArray([0, -1, -2, -3, -5], "km^2 s^-2")
    return sim


def test_shell_uses_occupied_volume_and_bulk_rest_frame(halo):
    star = FamilyFilter("star")
    calc = SatelliteEnvironment(
        "2 kpc",
        inner_radius="1000 pc",
        box_size=10,
        position=CenPos("com").filter(star),
        velocity=CenVel().filter(star),
        restoring_pressure="1e11 dyn cm^-2",
    )
    result = CalculatorBase.from_key(calc.signature_key)(halo)
    assert result["count"] == 2
    np.testing.assert_allclose(result["density"].in_units("g cm^-3"), 4 / 1.25)
    np.testing.assert_allclose(result["temperature"].in_units("K"), 3000)
    np.testing.assert_allclose(result["relative_velocity"].in_units("km s^-1"), [5.5, 0, 0])
    np.testing.assert_allclose(result["relative_speed"], 5.5)
    np.testing.assert_allclose(result["ram_pressure"].in_units("dyn cm^-2"), 3.2 * 5.5e5**2)
    np.testing.assert_allclose(result["stripping_ratio"], 9.68)


def test_restoring_force_uses_two_surface_densities():
    gas = SimArray([3, 0], "g cm^-2")
    star = SimArray(2, "g cm^-2").in_units("Msol pc^-2")
    p = stripping_pressure(gas, star)
    np.testing.assert_allclose(p.in_units("dyn cm^-2"), [12 * np.pi * units.G.in_units("cm^3 g^-1 s^-2"), 0])
    with pytest.raises(ValueError):
        stripping_pressure(-gas, star)
    with pytest.raises(units.UnitsException):
        stripping_pressure(gas, SimArray(1, "g"))


def test_orbit_uses_existing_trajectory_gaps_and_snapshot_order(halo):
    tracks = ParticleTrajectories(
        snapshots=(3, 5, 7, 9, 10),
        ids=(21,),
        id_field="iord",
        present=np.array([[True], [False], [True], [True], [True]]),
        position=SimArray([[[x, 0, 0]] for x in (0, np.nan, 2, 5, 0)], "kpc").in_units("pc"),
        velocity=SimArray(np.zeros((5, 1, 3)), "m s^-1"),
        fields={},
        reasons=(None, "missing", None, None, None),
        refs=(None,) * 5,
    )
    history = orbit_environment(tracks, {3: halo, 7: halo, 9: halo}, "0.2 kpc")
    assert history["snapshots"] == tracks.snapshots
    assert history["reasons"] == (None, "missing", None, "empty", "missing_snapshot")
    np.testing.assert_allclose(history["density"], [1, np.nan, 1, np.nan, np.nan])
    np.testing.assert_allclose(history["relative_speed"], [10, np.nan, 8, np.nan, np.nan])
    assert history["ram_pressure"].units == units.Unit("dyn cm^-2")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"radius": 0},
        {"radius": 1, "inner_radius": 1},
        {"radius": 1, "velocity": (1, 2)},
        {"radius": 1, "box_size": 0},
        {"radius": 1, "restoring_pressure": -1},
    ],
)
def test_invalid_orbit_configuration(halo, kwargs):
    with pytest.raises(ValueError):
        SatelliteEnvironment(**kwargs)(halo)


def test_empty_ambient_gas_and_unknown_fields(halo):
    assert np.isnan(SatelliteEnvironment(1)(halo.star)["ram_pressure"])
    assert np.isnan(SatelliteEnvironment(1, position=(5, 0, 0))(halo)["density"])
    with pytest.raises(KeyError):
        SatelliteEnvironment(1, temperature_field="missing")(halo)


def test_neighbor_distances_periodic_projection_self_and_duplicates(halo):
    r = NeighbourDensity(2, box_size="10 kpc")(halo.gas)
    np.testing.assert_allclose(r["distance"], [1, 1, 2, 2])
    np.testing.assert_allclose(r["number_density"].in_units("kpc^-3"), 2 / (4 * np.pi / 3 * np.array([1, 1, 8, 8])))
    np.testing.assert_allclose(r["overdensity"], np.asarray(r["number_density"]) / 0.004 - 1)
    pos = SimArray([[0, 0, 0], [0, 0, 1000], [3000, 4000, 0]], "pc")
    data = neighbour_density(pos, k=1, projection="z", mean_density="0.01 kpc^-2")
    np.testing.assert_allclose(data["distance"], [0, 0, 5])
    np.testing.assert_allclose(data["number_density"].in_units("kpc^-2"), [np.nan, np.nan, 1 / (25 * np.pi)])
    np.testing.assert_allclose(data["overdensity"][-1], 4 / np.pi - 1)
    assert np.isnan(neighbour_density(pos, k=3)["distance"]).all()
    assert np.isnan(neighbour_density(pos, k=1)["overdensity"]).all()


@pytest.mark.parametrize(
    "kwargs", [{"k": 0}, {"k": True}, {"k": 1.1}, {"box_size": np.nan}, {"mean_density": 0}, {"projection": "v"}]
)
def test_invalid_neighborhood(halo, kwargs):
    with pytest.raises(ValueError):
        neighbour_density(halo["pos"], **kwargs)


def test_potential_offset_and_empty_peak_preserve_units(halo):
    halo.properties.update(a=0.5, h=0.25)
    halo["pos"].units = "a kpc h^-1"
    peak = CenterOffset(box_size="20 kpc", scale="4 kpc")(halo)
    np.testing.assert_allclose(peak["offset"].in_units("kpc"), [-2, 0, 0])
    np.testing.assert_allclose(peak["distance"], 2)
    np.testing.assert_allclose(peak["normalized_distance"], 0.5)
    assert np.isnan(CenterOffset()(halo.star)["distance"])
    np.testing.assert_allclose(CenterOffset(reference=SimArray([1000, 0, 0], "pc"))(halo)["distance"], 17)


def test_ellipsoid_uses_columns_matches_volume_and_family_replay(halo):
    axes = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    selector = Ellipsoid("4 kpc", "1000 pc", "0.5 kpc", axes=axes)
    np.testing.assert_array_equal(selector(halo), [True, False, False, False, True])
    np.testing.assert_allclose(selector.volume(halo), 8 * np.pi / 3)
    np.testing.assert_allclose(selector.volume().in_units("kpc^3"), 8 * np.pi / 3)
    mask = Ellipsoid(3, 1, 0.5, axes=PrincipalAxes(source=InertiaTensor()))
    calc = Pipeline(
        {
            "m": ParamSum("mass").filter(mask & FamilyFilter("gas")),
            "offset": CenterOffset(),
            "local": NeighbourDensity(1, box_size=10),
        }
    )
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(halo)))
    assert float(data["m"]) == 9
    np.testing.assert_allclose(data["offset"]["distance"], 9)
    np.testing.assert_allclose(data["local"]["distance"], [0, 1, 1, 1, 0])


@pytest.mark.parametrize(
    "selector", [Ellipsoid(1, 2, 0), Ellipsoid(1, 2, 3, axes=np.ones((3, 3))), Ellipsoid(1, 2, 3, cen=(0,))]
)
def test_invalid_ellipsoid(halo, selector):
    with pytest.raises(ValueError):
        selector(halo)
