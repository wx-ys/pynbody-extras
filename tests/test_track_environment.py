"""External fields sampled along trajectories and their observed time intervals."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import (
    ParticleSample,
    SPHSample,
    particle_trajectories,
    phase_residence,
    trajectory_environment,
)


def targets(x=(0, 1, 5), ids=(3, 1, 2, 2, 9)):
    stars = pynbody.new(star=len(x))
    stars["pos"].units = "kpc"
    stars["vel"].units = "m s^-1"
    stars["x"][:] = x
    stars["vy"][:] = 4000
    stars["iord"] = np.arange(1, len(x) + 1)
    return ParticleSample(ids)(stars)


def medium(temp=1e4, density=1):
    gas = pynbody.new(gas=2)
    gas["pos"].units = "pc"
    gas["vel"].units = "km s^-1"
    gas["mass"].units = "Msol"
    gas["x"][:] = [0, 1000]
    gas["vx"][:] = [3, -3]
    gas["mass"][:] = [1, 2]
    gas["rho"] = SimArray(np.array([1, 1]) * density, "g cm^-3")
    gas["smooth"] = SimArray([0.4, 0.4], "kpc")
    gas["temp"] = SimArray(np.array([temp, temp]) / 1e3, "1000 K")
    gas["metals"] = SimArray([0.1, 0.2], "1")
    gas["iord"] = np.array([2**63 + 1, 2**63 + 2], dtype=np.uint64)
    return gas


def test_batch_loads_only_observed_snapshots_and_shares_sph_pairs(monkeypatch):
    from pynbodyext.kernels import sampling

    gas = medium()
    calls = []

    def load(snap):
        calls.append(snap)
        if snap == 4:
            return gas[:0]
        return gas if snap == 1 else None

    frame = targets(x=[0, 0.45, 5])
    none = targets(ids=[9])
    tracks = particle_trajectories({1: frame, 2: None, 3: frame, 4: frame})
    tracks.position.convert_units("pc")
    tracks.velocity.convert_units("m s^-1")
    reference = SPHSample(tracks.position[0, :4], "vel")(gas)
    pairs = sampling._kernel_pairs
    queries = []

    def count(pos, h, points, box):
        queries.append(len(points))
        return pairs(pos, h, points, box)

    monkeypatch.setattr(sampling, "_kernel_pairs", count)
    env = trajectory_environment(tracks, load, fields=["temp", "rho", "vel", "metals"])
    assert calls == [1, 3, 4]
    assert queries == [4]
    assert env.snapshots == tracks.snapshots and env.refs == tracks.refs
    assert env.ids == tracks.ids
    np.testing.assert_array_equal(env.present, tracks.present)
    assert env.reasons[0] == ("no_support", None, None, None, "absent")
    assert env.reasons[1] == ("missing",) * 5
    assert env.reasons[2] == ("missing_snapshot",) * 4 + ("absent",)
    assert env.reasons[3] == ("empty",) * 4 + ("absent",)
    np.testing.assert_allclose(env.fields["vel"][0, :4], reference["values"])
    np.testing.assert_allclose(env.coverage[0, :4], reference["coverage"])
    np.testing.assert_allclose(env.fields["temp"][0, :4], [np.nan, 1e4, 1e4, 1e4])
    np.testing.assert_allclose(env.fields["metals"][0, 2], env.fields["metals"][0, 3])
    np.testing.assert_allclose(env.relative_velocity[0, 1], [-3, 4, 0])
    np.testing.assert_allclose(env.ram_pressure.in_units("dyn cm^-2")[0, 1], 25.0e10)
    assert np.isnan(env.ram_pressure[1:]).all()
    empty = trajectory_environment(particle_trajectories({1: none}), load)
    assert calls == [1, 3, 4] and empty.fields["vel"].shape == (1, 1, 3)
    assert empty.reasons == (("absent",),)


def test_periodic_nearest_generator_returns_exact_ids_distance_and_first_tie():
    frame = targets(x=[9.9, 1.1, 0.5])
    tracks = particle_trajectories({1: frame})
    gas = medium()
    env = trajectory_environment(tracks, {1: gas}, method="nearest", box_size="10000 pc")
    np.testing.assert_allclose(env.distance[0], [0.5, 0.1, 0.1, 0.1, np.nan])
    a, b = 2**63 + 1, 2**63 + 2
    assert env.generator_ids == ((a, a, b, b, None),)
    assert env.reasons == ((None, None, None, None, "absent"),)
    np.testing.assert_allclose(env.fields["vel"][0, :4, 0], [3, 3, -3, -3])
    periodic = trajectory_environment(tracks, {1: gas}, box_size={1: 10})
    isolated = trajectory_environment(tracks, {1: gas})
    assert periodic.coverage[0, 1] > 0 and isolated.coverage[0, 1] == 0


def linear_grid():
    z, x, y = np.meshgrid([0, 2], [0, 1, 2], [0, 2], indexing="ij")
    return {
        "axes": ("z", "x", "y"),
        "edges": (np.array([-1, 1, 3]), np.array([-0.5, 0.5, 1.5, 2.5]), np.array([-1, 1, 3])),
        "temp": SimArray(1 + x + 2 * y + 3 * z, "1e4 K"),
        "rho": SimArray(np.full(x.shape, 1e3), "kg m^-3"),
        "vel": SimArray(np.stack([x, 0 * y, 0 * z], axis=-1), "km s^-1"),
    }


def test_grid_in_stored_axis_order_preserves_vector_components_and_coverage():
    frame = targets(x=[0.25, 1.75, 5])
    frame["position"][:4, 1:] = [1, 2]
    env = trajectory_environment(particle_trajectories({1: frame}), {1: linear_grid()}, method="grid")
    np.testing.assert_allclose(env.fields["temp"][0], [np.nan, 9.25e4, 10.75e4, 10.75e4, np.nan])
    np.testing.assert_allclose(env.ram_pressure[0, 1], (0.25**2 + 16) * 1e10)
    np.testing.assert_array_equal(env.coverage[0], [0, 1, 1, 1, 0])
    assert env.reasons[0][0] == "no_support"
    assert env.generator_ids is None and env.distance is None


def test_pressure_and_residence_preserve_gaps_and_repeated_rows():
    frame = targets(x=[0, 1, 0])
    tracks = particle_trajectories({1: frame, 2: frame, 3: frame, 4: None, 5: frame, 7: frame})
    snapshots = {1: medium(1e3, 1), 2: medium(1e4, 3), 3: medium(3e4, 5), 5: medium(100, 10), 7: medium(2e5, 10)}
    env = trajectory_environment(tracks, snapshots)
    times = {1: 0, 2: "2000 Myr", 3: 3, 5: 4, 7: 6}
    hist = phase_residence(
        env, times_gyr=times, temperature_cuts=SimArray([10, 100], "1000 K"), pressure_threshold="7.5e11 dyn cm^-2"
    )
    np.testing.assert_allclose(hist["observed_time"].in_units("Gyr"), [3, 3, 3, 3, 0])
    np.testing.assert_allclose(hist["residence_time"][:4], np.tile([1, 2, 0], (4, 1)))
    np.testing.assert_array_equal(hist["transitions"][:4, 0, 1], 1)
    assert hist["transitions"].sum() == 4
    np.testing.assert_allclose(hist["ram_pressure_integral"].in_units("dyn cm^-2 Gyr")[:4], 25e10 * 8)
    assert np.isnan(hist["ram_pressure_integral"][-1])
    np.testing.assert_allclose(hist["above_threshold_time"][:4], 2)
    np.testing.assert_array_equal(hist["phase"][:, 0], [0, 1, 1, -1, 0, 2])
    gap = phase_residence(env, times_gyr=times, temperature_cuts=[1e4, 1e5], max_snapshot_gap=2)
    np.testing.assert_allclose(gap["residence_time"][:4], np.tile([2, 2, 1], (4, 1)))
    assert gap["transitions"][:, 0, 2].sum() == 4


def test_phase_only_and_masked_grid_leave_invalid_pressure_out_of_reduction():
    frame = targets(x=[0, 1, 0], ids=[1, 2])
    tracks = particle_trajectories({1: frame, 2: frame, 3: frame})
    grid = linear_grid()
    grid["rho"][0, 0, 0] = np.nan
    env = trajectory_environment(tracks, {1: grid, 2: grid, 3: linear_grid()}, method="grid")
    history = phase_residence(env, times_gyr={1: 0, 2: 1, 3: 2})
    np.testing.assert_allclose(history["observed_time"], [2, 2])
    np.testing.assert_allclose(history["pressure_observed_time"], [0, 2])
    assert np.isnan(history["ram_pressure_integral"][0])
    env = trajectory_environment(tracks, {1: grid, 2: linear_grid()}, fields=["temp"], method="grid")
    history = phase_residence(env, times_gyr={1: 0, 2: 1})
    assert "ram_pressure_integral" not in history
    np.testing.assert_allclose(history["observed_time"], [1, 1])


def test_incomplete_grid_fields_still_require_time_and_keep_phase():
    frame = targets(ids=[1])
    tracks = particle_trajectories({1: frame, 2: frame, 3: frame})
    grid = linear_grid()
    grid["rho"][0, 0, 0] = np.nan
    env = trajectory_environment(tracks, {1: linear_grid(), 2: grid, 3: linear_grid()}, method="grid")
    assert env.reasons[1] == ("partial",)
    with pytest.raises(ValueError, match="times_gyr"):
        phase_residence(env, times_gyr={1: 0, 3: 2})
    history = phase_residence(env, times_gyr={1: 0, 2: 1, 3: 2})
    np.testing.assert_allclose(history["observed_time"], [2])
    np.testing.assert_allclose(history["pressure_observed_time"], [0])
    assert np.isnan(history["ram_pressure_integral"][0])


def test_custom_units_and_missing_temperature():
    frame = targets(ids=[1])
    env = trajectory_environment(
        particle_trajectories({1: frame}), {1: medium()}, fields={"vel": "m s^-1", "rho": "kg m^-3"}
    )
    np.testing.assert_allclose(env.fields["vel"][0, 0], [3000, 0, 0])
    np.testing.assert_allclose(env.fields["rho"][0, 0], 1000)
    np.testing.assert_allclose(env.ram_pressure[0, 0], 25e10)
    with pytest.raises(ValueError, match="temp"):
        phase_residence(env, times_gyr={1: 0})


def test_sph_invalid_temperature_not_hidden_by_positive_neighbours():
    gas = medium()
    gas["temp"][0] = -1
    frame = targets(x=[0.5], ids=[1])
    with pytest.raises(ValueError, match="temp"):
        trajectory_environment(particle_trajectories({1: frame}), {1: gas})


@pytest.mark.data
def test_stellar_positions_in_gadget_gas_agree_with_separate_field_samples(subfind):
    subfind.physical_units()
    halo = subfind.halos()[0]
    stars, gas = halo.star, halo.gas
    frame = ParticleSample(stars["iord"])(stars)
    env = trajectory_environment(particle_trajectories({103: frame}), {103: gas})
    assert np.count_nonzero(env.coverage) > 0
    for name, unit in [("temp", "K"), ("rho", "g cm^-3"), ("vel", "km s^-1")]:
        reference = SPHSample(frame["position"], name, field_units=unit)(gas)
        np.testing.assert_allclose(env.fields[name][0], reference["values"], rtol=1e-12)
        np.testing.assert_allclose(env.coverage[0], reference["coverage"], rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fields": []},
        {"fields": "rho"},
        {"fields": ["temp", "temp"]},
        {"method": "wrong"},
        {"box_size": 0},
        {"box_size": 2, "method": "grid"},
    ],
)
def test_invalid_trajectory_inputs(kwargs):
    with pytest.raises(ValueError):
        trajectory_environment(particle_trajectories({1: targets()}), {1: medium()}, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"times_gyr": {1: 1, 2: 1}},
        {"times_gyr": {1: 1}},
        {"max_snapshot_gap": 0},
        {"temperature_cuts": [1, 1]},
        {"temperature_cuts": np.ma.array([100.], mask=True)},
        {"temperature_cuts": [-1]},
        {"pressure_threshold": -1},
    ],
)
def test_invalid_history_inputs(kwargs):
    env = trajectory_environment(particle_trajectories({1: targets(), 2: targets()}), {1: medium(), 2: medium()})
    with pytest.raises(ValueError):
        phase_residence(env, **{"times_gyr": {1: 0, 2: 1}, **kwargs})
