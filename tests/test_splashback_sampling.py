"""Position-only queries skip velocity I/O and preserve missing and repeated particle data."""

import numpy as np
import pynbody
import pytest
from test_particle_trajectories import snapshot
from test_splashback import CLOCK, ORBIT
from test_track_environment import medium

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.properties import (
    ParticleSample,
    orbit_environment,
    particle_trajectories,
    splashback_events,
    trajectory_environment,
)


def test_position_only_is_replayable_without_reading_velocity_and_confirms_first_orbits():
    ids = [2**64 - 1, 1, 2**64 - 1]
    calc = ParticleSample(ids, include_velocity=False)
    assert calc.signature_key != ParticleSample(ids).signature_key
    assert ParticleSample(ids).signature_key == ParticleSample(ids, include_velocity=True).signature_key
    plan = CalculatorBase.from_key(calc.signature_key)
    sim = pynbody.new(dm=1)
    sim["iord"] = np.array([ids[0]], dtype=np.uint64)
    sim["pos"].units = "kpc"
    del sim["vel"]
    frames = {}
    codec = ValueCodec(portable_only=True)
    for k, x in enumerate(ORBIT):
        sim["pos"][0, 0] = x
        frames[k] = codec.decode(codec.encode(plan(sim.dm)))
        assert frames[k]["velocity"] is None
    tracks = particle_trajectories(frames)
    assert tracks.velocity is None
    events = splashback_events(tracks, 10, times_gyr=CLOCK)
    np.testing.assert_allclose(events.apocentre_radius, [12, np.nan, 12])
    assert events.reasons.tolist() == [None, "particle_missing", None]
    with pytest.raises(ValueError, match="velocit"):
        splashback_events(tracks, 10, times_gyr=CLOCK, velocity_frame="proper")


def test_mixed_velocity_coverage_and_non_boolean_options_fail_explicitly():
    gas = snapshot(2).gas
    full = ParticleSample([7])(gas)
    position = ParticleSample([7], include_velocity=False)(gas)
    for start, end in ((full, position), (position, full)):
        with pytest.raises(ValueError, match="velocit"):
            particle_trajectories({2: start, 3: end})
    for value in (0, 1, None, "no"):
        with pytest.raises(ValueError, match="include_velocity"):
            ParticleSample([7], include_velocity=value)


def test_position_only_tracks_allow_ambient_measurements_but_prevent_relative_speeds():
    frame = ParticleSample([7], include_velocity=False)(snapshot(0).gas)
    tracks = particle_trajectories({1: frame})
    gas = medium()
    env = trajectory_environment(tracks, {1: gas}, method="nearest", fields=["rho", "vel"])
    np.testing.assert_allclose(env.fields["vel"][0, 0], [3, 0, 0])
    assert env.relative_velocity is None and env.ram_pressure is None
    with pytest.raises(ValueError, match="velocit"):
        orbit_environment(tracks, {1: gas}, 1.5)


def test_empty_selection_and_unknown_target_ids_are_valid_non_detections():
    tracks = particle_trajectories({2: ParticleSample([], include_velocity=False)(snapshot(1).gas)})
    events = splashback_events(tracks, 10, times_gyr={2: 1})
    assert events.phase.shape == (1, 0)
    assert events.masks(2, ids=[1, 2, 3])["unknown"].all()


def test_standalone_example_checks_both_independent_controls():
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "splashback.py"), run_name="__main__")
