"""Geometry, coverage and integer identity controls for sampled trajectories."""

from itertools import permutations

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import ParticleSample, first_infall, particle_trajectories


def frame(point, parent=0, *, unit="kpc", dtype=np.float64):
    sim = pynbody.new(gas=1)
    sim["iord"] = np.array([17], dtype=np.uint64)
    sim["ParentID"] = np.array([parent], dtype=np.uint64)
    del sim["pos"]
    sim["pos"] = SimArray(np.array([point], dtype=dtype), unit)
    return sim


def history(points, **options):
    sample = ParticleSample([17], include_velocity=False)
    return particle_trajectories({i: sample(frame(p, **options)) for i, p in enumerate(points)})


TIMES = {0: 0.0, 1: 0.01, 2: 10.0}


@pytest.mark.parametrize("point", list(permutations((3, 4, 12))))
@pytest.mark.parametrize("unit,factor", [("kpc", 1), ("pc", 1000), ("Mpc", 0.001)])
def test_rotation_and_length_units_cannot_create_a_cycle(point, unit, factor):
    outside = np.array(point) * factor
    tracks = history([[0, 0, 0], outside, [0, 0, 0]], unit=unit)
    (event,) = tracks.recycling_events(13, times_gyr=TIMES)
    assert event.ejection == (0, 1) and event.return_interval == (1, 2)
    assert event.duration_bounds_gyr == (0, 10)
    falling = history([outside * 2, outside, [0, 0, 0]], unit=unit)
    (entry,) = first_infall(falling, 13, times_gyr=TIMES)
    assert entry.outer.snapshots == (1, 2)
    assert entry.inner.snapshots == (1, 2)


@pytest.mark.parametrize(
    "radius",
    [2.0, SimArray(2000.0, "pc"), SimArray(0.002, "Mpc"), "0.002 Mpc", {0: 2.0, 1: SimArray(0.002, "Mpc"), 2: 2.0}],
)
def test_nested_and_recycling_apertures_use_identical_strict_boundary(radius):
    tracks = history([[3, 0, 0], [2, 0, 0], [1, 0, 0]])
    (entry,) = first_infall(tracks, radius, times_gyr=TIMES)
    assert entry.outer.snapshots == (1, 2)
    (cycle,) = history([[0, 0, 0], [2, 0, 0], [0, 0, 0]]).recycling_events(radius)
    assert cycle.return_interval == (1, 2)
    (nested,) = first_infall(tracks, SimArray(0.004, "Mpc"), inner_fraction=0.5, times_gyr=TIMES)
    assert nested.inner.snapshots == (1, 2)


@pytest.mark.parametrize("dtype,delta", [(np.float64, 1.0e-12), (np.float32, 2.0e-6)])
def test_boundary_flag_keeps_resolved_neighbours_and_missing_rows_separate(dtype, delta):
    tracks = history([[1 - delta, 0, 0], [1, 0, 0], [1 + delta, 0, 0]], dtype=dtype)
    membership = tracks.aperture_membership(1)
    np.testing.assert_array_equal(membership["inside"][:, 0], [True, False, False])
    np.testing.assert_array_equal(membership["boundary"][:, 0], [False, True, False])
    tracks.present[1, 0] = False
    gap = tracks.aperture_membership(1)
    assert not gap["inside"][1, 0] and not gap["boundary"][1, 0]
    assert not tracks.recycling_events(1)


def test_moving_boundary_and_gaps_preserve_the_geometric_interpretation():
    track = history([[1, 0, 0]] * 3)
    radii = {0: 2.0, 1: 0.5, 2: 2.0}
    (cycle,) = track.recycling_events(radii, times_gyr=TIMES)
    assert cycle.duration_bounds_gyr == (0.0, 10.0)
    assert not track.recycling_events(2.0)
    np.testing.assert_array_equal(track.aperture_membership(radii)["radius_kpc"], [2.0, 0.5, 2.0])


def test_auxiliary_keys_preserve_host_changes_and_missing_rows_through_replay():
    a, b = 2**63 + 1, 2**63 + 2
    sample = ParticleSample([17, 5, 17], key_fields=("ParentID",), include_velocity=False)
    assert sample.signature_key != ParticleSample([17, 5, 17], include_velocity=False).signature_key
    clone = CalculatorBase.from_key(sample.signature_key)
    codec = ValueCodec(portable_only=True)
    frames = {i: codec.decode(codec.encode(clone(frame([1, 0, 0], key)))) for i, key in enumerate((a, b, a))}
    tracks = particle_trajectories(frames)
    keys = tracks.keys["ParentID"]
    assert keys.dtype == np.uint64
    assert keys[:, 0].tolist() == keys[:, 2].tolist() == [a, b, a]
    assert not tracks.present[:, 1].any()
    hosts = {a: 1.0, b: 3.0}
    assert [hosts[int(k)] for k in keys[:, 0]] == [1.0, 3.0, 1.0]
    frames[1]["keys"]["ParentID"] = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="integer"):
        particle_trajectories(frames)


def test_wide_integer_cannot_be_laundered_through_a_float_column():
    with pytest.raises(ValueError, match="key_fields"):
        ParticleSample([17], fields={"ParentID": "1"}, include_velocity=False)(frame([1, 0, 0], 2**63 + 1))


@pytest.mark.parametrize("keys", [("iord",), ("ParentID", "ParentID"), ("x",), ("mass",), "ParentID"])
def test_identity_fields_have_a_separate_integer_contract(keys):
    with pytest.raises(ValueError):
        ParticleSample([17], key_fields=keys, fields={"mass": "Msol"}, include_velocity=False)(frame([1, 0, 0]))


def test_adjacent_native_axis_distances_retain_strict_order():
    track = history([[np.nextafter(1.0, 0.0), 0.0, 0.0], [1, 0, 0], [np.nextafter(1.0, 2.0), 0.0, 0.0]])
    masks = track.aperture_membership(1.0)
    assert masks["inside"][:, 0].tolist() == [True, False, False]
    assert masks["boundary"][:, 0].tolist() == [False, True, False]


def test_auxiliary_zero_has_a_different_presence_from_an_absent_query():
    plan = ParticleSample([17, 9], key_fields=("ParentID",), include_velocity=False)
    tracks = particle_trajectories({0: plan(frame([1, 0, 0], 0)), 1: None})
    assert tracks.keys["ParentID"].tolist() == [[0, 0], [0, 0]]
    assert tracks.present.tolist() == [[True, False], [False, False]]


def test_archived_frames_without_precision_or_auxiliary_keys_still_assemble():
    sample = ParticleSample([17], include_velocity=False)
    frames = {}
    for i, x in enumerate([0.0, 2.0, 0.0]):
        entry = sample(frame([x, 0, 0]))
        entry.pop("position_error")
        entry.pop("keys")
        frames[i] = entry
    tracks = particle_trajectories(frames)
    assert not tracks.keys
    (cycle,) = tracks.recycling_events(2.0)
    assert cycle.return_interval == (1, 2)


def test_a_missing_host_and_mixed_integer_widths_never_use_a_float():
    plan = ParticleSample([17], key_fields=("ParentID",), include_velocity=False)
    entry = plan(frame([1, 0, 0], 2**63 + 1))
    earlier = plan(frame([1, 0, 0], 1))
    earlier["keys"]["ParentID"] = np.array([1], dtype=np.uint32)
    tracks = particle_trajectories({1: entry, 0: earlier})
    assert tracks.keys["ParentID"].dtype == np.uint64
    assert tracks.keys["ParentID"][:, 0].tolist() == [1, 2**63 + 1]
    earlier["keys"]["ParentID"] = np.ma.array([123], mask=True)
    with pytest.raises(ValueError, match="integer"):
        particle_trajectories({1: entry, 0: earlier})
    earlier["keys"]["ParentID"] = np.array([-1], dtype=np.int64)
    with pytest.raises(ValueError, match="integer"):
        particle_trajectories({1: entry, 0: earlier})


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf, 1.0])
def test_corrupt_position_precision_cannot_change_membership(bad):
    sample = ParticleSample([17], include_velocity=False)(frame([1, 0, 0]))
    sample["position_error"] = bad
    with pytest.raises(ValueError, match="position_error"):
        particle_trajectories({0: sample})


def test_angular_reordering_and_unobserved_rows_directly_in_the_kernel():
    from pynbodyext.kernels.radial import spherical_membership

    positions = np.array([[[3, 12, 4], [np.nan, np.nan, np.nan]], [[4, 12, 3], [0.0, 0.0, 0.0]]])
    presence = np.array([[True, False], [True, True]])
    result = spherical_membership(positions, presence, np.array([13.0, 13.0]), np.zeros(2))
    np.testing.assert_array_equal(result["boundary"], [[True, False], [True, False]])
    np.testing.assert_array_equal(result["inside"], [[False, False], [False, True]])


@pytest.mark.parametrize("name,unit", [("pos", "kpc"), ("vel", "km s^-1")])
@pytest.mark.parametrize("sign,dtype", [(1, np.uint64), (-1, np.int64)])
def test_integer_vector_components_are_checked_before_conversion(name, unit, sign, dtype):
    sim = frame([1, 0, 0])
    del sim[name]
    sim[name] = SimArray(np.array([[0, sign * 2**53, 0]], dtype=dtype), unit)
    sample = ParticleSample([17], include_velocity=name == "vel")
    key = "position" if name == "pos" else "velocity"
    assert int(sample(sim)[key][0, 1]) == sign * 2**53
    sim[name][0, 1] = sign * (2**53 + 1)
    with pytest.raises(ValueError, match=f"{name}.*exact integer"):
        sample(sim)
    assert not ParticleSample([99], include_velocity=name == "vel")(sim)["present"][0]
