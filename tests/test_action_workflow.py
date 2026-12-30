"""Graph identity, shared measurements, unit normalization and cold record reconstruction."""

import json
import subprocess
import sys

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from stellar_helpers import field, tracers

from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, CalculatorBase, InMemoryResultStore, Pipeline, ValueCodec


def test_shared_stellar_measurement_and_two_portable_postprocessors():
    stars = tracers([0.97, -0.52, 0.2], [2.0, 5.0, 4.0], polar=0.12)
    k = p.StellarKinematics(field(), axis=(0, 0, 1))
    a = p.OrbitalActions(source=k)
    g = p.GuidingCentre(source=k)
    graph = Pipeline({"a": a, "g": g, "features": k})
    replay = CalculatorBase.from_key(graph.signature_key)
    assert replay.signature_key == graph.signature_key
    store = InMemoryResultStore(codec=ValueCodec(portable_only=True))
    ref = replay.run(stars, store=store).store_ref
    read = store.fetch(ref).value
    assert isinstance(read["a"], p.ActionAngles) and isinstance(read["g"], p.GuidingOrbits)
    assert read["a"].valid.all() and read["g"].valid.all()
    np.testing.assert_array_equal(read["g"].ids, read["features"].ids)
    np.testing.assert_array_equal(read["a"].ids, stars["iord"])
    np.testing.assert_allclose(read["g"].lz, read["a"].jphi)
    np.testing.assert_allclose(read["g"].epsilon, read["features"].epsilon)
    assert a.signature_key != p.OrbitalActions(source=k, order=32).signature_key
    assert g.signature_key != p.GuidingCentre(source=k, min_lz=5).signature_key


def test_one_fitted_potential_track_and_cold_process_replay():
    model = p.PotentialExpansion(1.0, nmax=0, lmax=0)
    sim = pynbody.new(star=32)
    sim["pos"] = SimArray(np.random.default_rng(99).normal(size=(32, 3)), "kpc")
    sim["mass"] = SimArray(np.full(32, 1e8), "Msol")
    pos = SimArray([1000.0, 0.0, 400.0], "pc")
    vel = SimArray([0.0, 35000.0, 15000.0], "m s^-1")
    actions = p.OrbitalActions(pos, vel, source=model, method="spherical")
    guide = p.GuidingCentre(
        pos, vel, source=model, radii=SimArray([100.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0], "pc")
    )
    orbit = p.OrbitIntegration([1.0, 0, 0.4], [0.0, 35.0, 15.0], source=model, dt=2, steps=512, method="yoshida4")
    fitted = p.FitOrbitActions(source=orbit, toy=p.isochrone_potential(3e9, 0.5))
    graph = Pipeline({"a": actions, "g": guide, "fit": fitted, "track": orbit})
    key = graph.signature_key
    assert CalculatorBase.from_key(key).signature_key == key
    pos[:] = vel[:] = 0
    result = graph(sim)
    np.testing.assert_allclose(result["a"].jphi, [35])
    np.testing.assert_allclose(result["g"].lz, [35])
    assert isinstance(result["fit"], p.OrbitActionFit)
    data = json.dumps([key, ValueCodec(portable_only=True).encode(result)])
    code = """
import json,sys
from pynbodyext.calculate import CalculatorBase,ValueCodec
key,encoded=json.load(sys.stdin)
data=ValueCodec(portable_only=True).decode(encoded)
assert type(data["track"]).__name__=="OrbitTrack"
assert type(data["a"]).__name__=="ActionAngles"
assert type(data["g"]).__name__=="GuidingOrbits"
assert type(data["fit"]).__name__=="OrbitActionFit"
assert type(data["fit"].toy).__name__=="PotentialModel"
assert data["a"].jphi[0]==35
assert not any(name.startswith("pynbodyext.extensions.properties.") for name in sys.modules)
assert CalculatorBase.from_key(key).signature_key==key
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], input=data, text=True, check=True)


def test_guide_from_bound_rotation_curve_and_limits():
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray([[0.1, 0.0, 0.0], [-0.1, 0, 0]], "kpc")
    sim["mass"] = SimArray([1e10, 1e10], "Msol")
    curve = p.RotationCurve(Bin1D("rxy", edges=[0, 2, 4, 6, 8]))
    speed = float(curve(sim)["v_circ"][1])
    plan = p.GuidingCentre([3.0, 0.0, 0.0], [0.0, -speed, 0.0], source=curve)
    guide = CalculatorBase.from_key(plan.signature_key)(sim)
    assert guide.valid[0] and guide.guiding_radius[0] == pytest.approx(3.0)
    assert np.isnan(guide.epsilon[0]) and guide.epsilon_local[0] == pytest.approx(-1)
    with pytest.raises(ValueError):
        p.OrbitalActions([1, 0, 0], source=curve)
    with pytest.raises(ValueError):
        p.GuidingCentre(source=curve, radii=[0, 1])
    with pytest.raises(ValueError):
        p.FitOrbitActions(source=curve, toy=2)


@pytest.mark.parametrize("options", [{"theta": 0.2}, {"block_size": 8, "atol": 1e-7}])
def test_action_integral_rejects_shared_receiver_expansions(options):
    require_native()
    field = p.particle_field([[0, 0, 0]], [1e11], method="fmm", threads=1, **options)
    # Changing order or taking just one star changes the other targets of the same field query.
    with pytest.raises(ValueError, match="block_size=1"):
        p.orbital_actions(field, [5, 0, 1.1], [18, 135, 18], method="spherical", order=32, rtol=1e-4)


@pytest.mark.parametrize(
    "method,options", [("direct", {}), ("tree", {}), ("fmm", {"theta": 0}), ("fmm", {"block_size": 1})]
)
def test_fixed_particle_queries_recover_kepler_phases_in_batches(method, options):
    require_native()
    x = np.array([[3, 0, 0.4], [5, 0, 1.1], [7, 0, 0.7]])
    v = np.array([[12, -220, 32], [18, 135, 18], [12, -19, 2]])
    field = p.particle_field([[0, 0, 0]], [1e11], method=method, threads=1, **options)
    expected = p.orbital_actions(p.isochrone_potential(1e11, 0), x, v)
    many = p.orbital_actions(field, x, v, method="spherical")
    one = p.orbital_actions(field, x[-1], v[-1], method="spherical")
    assert many.valid.all() and one.valid.all()
    for name in ("actions", "angles", "frequencies"):
        np.testing.assert_allclose(many[name], expected[name], rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(one[name], many[name][-1:], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("nphi", [4, 13])
def test_midplane_solver_survives_guiding_recipe_replay(nphi):
    require_native()
    sim = pynbody.new(dm=1)
    sim["pos"] = SimArray(np.zeros((1, 3)), "kpc")
    sim["mass"] = SimArray([1e11], "Msol")
    rings = Bin1D("rxy", edges=[0, 2, 4, 6, 8, 10])
    curve = p.RotationCurve(rings, method="midplane", solver="fmm", theta=0, multipole_order=5, threads=1, nphi=nphi)
    x = np.outer([3, 5, 7], [1.0, 0, 0])
    acc = np.asarray(p.isochrone_potential(1e11, 0).acceleration(x))
    signs = np.array([-1, 1, -1])
    v = np.outer(signs * np.sqrt(-x[:, 0] * acc[:, 0]), [0, 1.0, 0])
    plan = p.GuidingCentre(x, v, source=curve)
    restored = CalculatorBase.from_key(plan.signature_key)
    assert restored.signature_key == plan.signature_key
    guide = restored(sim)
    assert guide.valid.all() and not guide.circularity_valid.any()
    np.testing.assert_allclose(guide.guiding_radius, x[:, 0], rtol=1e-12)
    np.testing.assert_allclose(guide.epsilon_local, signs, rtol=1e-12)


def test_example_phase_tracks_the_pattern_once_and_respects_degeneracies():
    from examples.actions_and_migration import resonant_phase

    # A Kepler ellipse has no apsidal precession. A constant inertial
    # angle in this degenerate field alone says nothing about trapping.
    model = p.isochrone_potential(1e11, 0)
    x, v = [5, 0, 0], [22, 240, 0]
    track = model.integrate(
        x, v, dt=-0.5, steps=512, start=200, pattern_speed=12, phase=-0.32, method="dop853", rtol=1e-12
    )
    phase = resonant_phase(model, track, [1, -1, 0])
    theta = np.asarray(p.orbital_actions(model, x, v).angles[0])
    expected = theta[0] - theta[1] - 0.32 + 12 * np.asarray(track.time.in_units("kpc s km^-1"))
    np.testing.assert_allclose(phase[:, 0], expected, atol=2e-9, rtol=0)
    assert np.isnan(resonant_phase(model, track, [1, 0, -1])).all()
    assert np.isnan(resonant_phase(model, track, [100, -100, 0])).all()
    with pytest.raises(ValueError, match="integer triple"):
        resonant_phase(model, track, [0, 0, 0])


def test_example_migration_replays_the_intervention():
    from examples.actions_and_migration import measure

    history = measure()
    step = history.compare(10, 11)
    assert step.missing_ids.tolist() == [31] and step.birth_ids.tolist() == [100]
    control = step.shared_ids >= 4
    for name in ("guiding_radius", "lz", "jr", "jz"):
        np.testing.assert_allclose(step.delta(name)[control], 0, atol=2e-6)
    assert (step.delta("lz")[~control] > 0).all()
    assert (step.delta("guiding_radius", "potential_effect")[control] < 0).all()


def test_static_library_and_guiding_circles_have_an_independent_energy_normalization():
    model = p.isochrone_potential(1e11, 2)
    x = [[5, 0, 1], [5, 0, 1], [2, 0, 0], [5, 0.8, 0.2]]
    v = [[30, -115, 40], [30, 115, 40], [0, 80, 5], [10, 45, -60]]
    ids = np.arange(4, dtype=np.uint64) + 2**63
    starts = p.orbit_starts(x, v, ids=ids)
    orbit = p.build_library(model, starts, dt=0.5, steps=512, method="yoshida4", max_samples=12)
    guide = p.guiding_centre(model, x, v)
    launch = p.orbital_actions(model, x, v)
    assert orbit.valid.all() and guide.circularity_valid.all() and launch.valid.all()
    # Setting JR = 0 in the spherical isochrone gives Jc = I - GM b / I.
    gm = model.gravity * 1e11
    energy = 0.5 * np.sum(np.square(v), axis=1) - gm / (2 + np.sqrt(4 + np.sum(np.square(x), axis=1)))
    invariant = gm / np.sqrt(-2 * energy)
    expected = np.cross(x, v)[:, 2] / (invariant - 2 * gm / invariant)
    for actual in (orbit.epsilon, guide.epsilon):
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
    assert np.all(np.abs(guide.epsilon_local - expected) > 0.1)
    assert np.all(np.abs(orbit.circularity - expected) > 0.01)
    np.testing.assert_allclose(orbit.mean_lz, launch.jphi, atol=1e-9, rtol=0)
    sample = orbit.replay(inertial=True)
    np.testing.assert_array_equal(sample.source_ids, ids[sample.orbit_index])
    visited = p.orbital_actions(model, sample.position, sample.velocity)
    assert visited.valid.all()
    np.testing.assert_allclose(visited.actions, launch.actions[sample.orbit_index], rtol=0, atol=4e-4)
    rotating = p.build_library(model, starts, dt=0.5, steps=64, method="yoshida4", pattern_speed=17.0)
    assert rotating.valid.all() and np.isnan(rotating.epsilon).all()
