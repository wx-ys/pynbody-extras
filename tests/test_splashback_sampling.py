"""Position-only queries skip velocity I/O and preserve missing and repeated particle data."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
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


def test_six_dimensional_mixing_requires_velocities_before_estimating_density():
    from test_phase_space_mixing import stars

    from pynbodyext.properties import PhaseSpaceMixing

    ids = [2**63 + i for i in range(40)]
    sample = ParticleSample(ids, include_velocity=False, fields={"mass": "Msol"})
    frame = sample(stars(ids))
    with pytest.raises(ValueError, match="velocit"):
        PhaseSpaceMixing({1: frame}).measure([0], k=8)


def test_position_only_branch_recovers_turns_and_receipts_after_database_close(tmp_path):
    from pathlib import Path

    from test_database_trees import catalogue

    from pynbodyext import Database, StudyTable
    from pynbodyext.properties import splashback_radius

    times = {10 + i: t for i, t in CLOCK.items()}
    ids = [2**63 + 1, 2**63 + 3]

    def read_orbit(path):
        sim = pynbody.load(path)
        k = int(Path(path).name.split("_")[-1]) - 10
        sim["iord"] = np.asarray([*ids, 4, 5], dtype=np.uint64)
        sim["pos"] = SimArray([[ORBIT[k], 0, 0], [0, 1.1 * ORBIT[k], 0], [0, 0, 0], [0, 0, 0]], "kpc")
        return sim

    n = len(times)
    links = {
        "SnapNum": list(reversed(times)),
        "SubfindID": [8] * n,
        "SubhaloID": list(range(100, 100 + n)),
        "FirstProgenitorID": [*range(101, 100 + n), -1],
        "DescendantID": [-1, *range(100, 99 + n)],
    }
    with Database("sqlite://", journal_mode=None) as db:
        cats = {s: catalogue(db, tmp_path / f"snap_{s}", s)[0] for s in times}
        branch = db.import_sublink(links, name="halo", revision="1", root=(20, 8), catalogues=cats)
        db.bind_loader("default", read_orbit)
        table = branch.study(calculations={"dm": ParticleSample(ids[::-1], include_velocity=False)}).run()
        receipt = table.timeline.cell((17, 8), "dm").ref
        table.save(tmp_path / "branch.json")

    tracks = particle_trajectories(StudyTable.load(tmp_path / "branch.json"), "dm")
    events = splashback_events(tracks, 10, times_gyr=times, coverage_kpc=20, max_step_gyr=1.2)
    assert tracks.velocity is None and events.refs[7] == receipt and receipt is not None
    assert events.ids == tuple(ids[::-1]) and events.snapshots == tuple(times)
    np.testing.assert_allclose(events.apocentre_radius, [13.2, 12])
    result = splashback_radius(events, 17, dynamical_time_gyr=4, min_effective=1)
    assert result.count == 2 and float(result.mean) == pytest.approx(12.6)


def test_large_particle_queries_preserve_ids_without_per_id_encoding_objects(monkeypatch):
    from pynbodyext.calculate.result import _encoding

    ids = (0, 2**64 - 1, *range(4096), 2**63 + 1, 0)
    original = _encoding._Encoded
    allocations = 0

    def count_allocations(*args, **kwargs):
        nonlocal allocations
        allocations += 1
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_encoding, "_Encoded", count_allocations)
        encoded = _encoding._Encoder.encode_value(ids, "ids", 0)
    assert encoded == original({"type": "tuple", "items": list(ids)})
    assert allocations == 1

    query = ParticleSample(ids, include_velocity=False)
    recipe = query.to_signature()
    copy = CalculatorBase.from_signature(recipe.to_json())
    assert copy.ids == ids and copy.to_signature().hash == recipe.hash
    object.__setattr__(copy, "ids", (*ids[:-1], 1))
    with pytest.raises(ValueError, match="changed"):
        copy(snapshot(0).gas)


def test_integer_tuple_encoding_keeps_mixed_types_and_registered_references(monkeypatch):
    from pynbodyext.calculate.result import _encoding

    encode = _encoding._Encoder.encode_value
    mixed = encode((1, True, np.int64(3)), "mixed", 0).value["items"]
    assert mixed[1] is True and mixed[2]["type"] == "numpy_scalar"
    output = 2**63 + 1
    monkeypatch.setattr(_encoding, "is_calculator_node", lambda v: v is output)
    value = encode((1, output), "refs", 0, output_names={id(output): "sample"})
    assert value.value["items"] == [1, {"type": "pipeline_output", "key": "sample"}]
