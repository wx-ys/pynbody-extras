"""Stellar cohort, component and migration histories agree on formation intervals."""

import numpy as np
import pytest
from pynbody.array import SimArray
from test_phase_space_mixing import timeline
from test_radial_migration import stars

from pynbodyext.calculate import ValueCodec
from pynbodyext.properties import PhaseSpaceMixing, component_history, radial_migration


def feature(number, value, kind="time"):
    return stars([number], [1.0], [5.0], [value], clock=kind)


def test_reappearing_component_cannot_report_a_second_birth():
    parts = {
        s: feature(number, date).decompose("circularity")
        for s, number, date in ((1, 41, 0.4), (2, 42, 0.6), (3, 41, 2.5))
    }
    with pytest.raises(ValueError, match="earlier|birth|formation"):
        component_history(parts, times_gyr={1: 1, 2: 2, 3: 3})
    parts[3] = feature(41, 0.4).decompose("circularity")
    step = component_history(parts, times_gyr={1: 1, 2: 2, 3: 3}).intervals[1]
    assert step.birth_mass.sum() == 0 and step.entered_mass.sum() == 5


@pytest.mark.parametrize("scale,conflict", [(0.1, True), (0.3, False)])
def test_mixed_clock_birth_intervals_are_consistent(scale, conflict):
    frames = {1: feature(11, 1.0), 2: feature(17, 3.0), 3: feature(17, scale, "scale_factor")}
    clock = {"times_gyr": {1: 2, 2: 4, 3: 6}, "scale_factors": {1: 0.2, 2: 0.4, 3: 0.6}}
    if conflict:
        with pytest.raises(ValueError, match="interval"):
            radial_migration(frames, edges=[0, 2, 4], **clock)
    else:
        history = radial_migration(frames, edges=[0, 2, 4], **clock)
        assert history.intervals[0].birth_ids.size == 1


@pytest.mark.parametrize("value,unit,newborn", [(0.7, "Gyr", False), (700.0, "Myr", False), (700.01, "Myr", True)])
def test_entry_at_prior_epoch_is_not_a_birth(value, unit, newborn):
    left = feature(9, 0.4)
    right = feature(17, 0.7)
    right["formation"] = SimArray([value], unit)
    codec = ValueCodec(portable_only=True)
    right = codec.decode(codec.encode(right))
    frames = {1: left, 2: right}
    times = {1: 0.7, 2: 6}
    parts = {s: f.decompose("circularity") for s, f in frames.items()}
    step = component_history(parts, times_gyr=times).intervals[0]
    assert step.birth_mass.sum() == (5 if newborn else 0)
    migration = radial_migration(frames, times_gyr=times, edges=[0, 2, 4])
    assert migration.intervals[0].birth_ids.size == int(newborn)


def test_formation_membership_requires_the_same_side_of_the_cut():
    ids, frames = timeline()
    for key, value in ((1, 0.4), (3, 0.4000001)):
        frames[key]["fields"]["aform"][:] = value
    mixing = PhaseSpaceMixing(frames)
    with pytest.raises(ValueError, match="interval|window"):
        mixing.measure([0, 1], formed=(0, 0.4))
    assert len(mixing.measure([0, 1], formed=(0, 0.5)).ids) == len(ids)


def test_formation_window_in_equivalent_physical_units():
    ids, frames = timeline()
    for key in (1, 3):
        column = frames[key]["fields"]["aform"]
        frames[key]["fields"]["time"] = SimArray(np.full(len(column), 71.0), "Myr")
    mixing = PhaseSpaceMixing(frames)
    for end in ("71 Myr", "0.071 Gyr"):
        pop = mixing.measure([0, 1], formed=("0 Myr", end), formation_field="time")
        assert len(pop.ids) == len(ids)
        next_window = mixing.measure([0, 1], formed=(end, "72 Myr"), formation_field="time")
        assert not next_window.ids


def test_migration_rejects_a_new_birth_after_missing_outputs():
    frames = {1: feature(41, 0.4), 2: None, 3: feature(42, 0.6), 4: feature(41, 3.5)}
    times = {1: 1, 3: 3, 4: 4}
    with pytest.raises(ValueError, match="earlier observation"):
        radial_migration(frames, times_gyr=times, edges=[0, 2, 4])
    frames[4] = feature(41, 0.4)
    step = radial_migration(frames, times_gyr=times, edges=[0, 2, 4]).intervals[-1]
    assert not step.birth_ids.size and len(step.entered_ids) == 1


@pytest.mark.parametrize("unit,cut", [("Gyr", 0.3), ("Myr", 300.1), ("1", 0.3)])
def test_single_precision_cohort_after_sampling_and_storage(unit, cut):
    from test_phase_space_mixing import stars as tracer_stars

    from pynbodyext.properties import ParticleSample, particle_trajectories

    ids = [2**63 + i for i in range(64)]
    sim = tracer_stars(ids)
    field = "formed"
    single = np.float32(cut)
    values = np.array([single, np.nextafter(single, np.float32(np.inf))] * 32, dtype=np.float32)
    sim[field] = SimArray(values, unit)
    target = "1" if unit == "1" else "Gyr"
    sample = ParticleSample(ids, fields={"mass": "Msol", field: target})(sim)
    codec = ValueCodec(portable_only=True)
    reopened = codec.decode(codec.encode(sample))
    bound = cut if unit == "1" else f"{cut} {unit}"
    direct = {**sample, "fields": {**sample["fields"], field: sim[field]}}
    direct.pop("single_scales", None)
    with pytest.raises(ValueError, match="float32"):
        particle_trajectories({1: {**sample, "single_scales": {field: -1.0}}})
    for frame in (reopened, direct):
        tracks = particle_trajectories({1: frame})
        result = PhaseSpaceMixing(tracks).measure([0, 1], formed=(0, bound), formation_field=field, k=8)
        assert list(result.ids) == ids[::2]


def test_original_double_values_are_not_rounded_to_single_precision():
    ids, frames = timeline()
    for key in (1, 3):
        frames[key]["fields"]["time"] = SimArray(np.full(len(ids), float(np.float32(0.3))), "Gyr")
    pop = PhaseSpaceMixing(frames).measure([0, 1], formed=(0, 0.3), formation_field="time")
    assert not pop.ids
