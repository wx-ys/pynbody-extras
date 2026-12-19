"""Particle ownership, contamination and tracer parents in one snapshot."""

from pathlib import Path

import h5py
import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties.membership import map_tracer_parents, particle_membership, zoom_contamination


def sample(rows, **changes):
    options = {
        "family_size": 12,
        "fof_offsets": [1, 6, 6, 10],
        "fof_lengths": [5, 0, 3, 2],
        "subhalo_offsets": [1, 3, 3, 7, 10],
        "subhalo_lengths": [2, 0, 2, 2, 1],
        "central_subhalos": [0, -1, 3, -1],
    }
    return particle_membership(rows, **(options | changes))


def test_half_open_ranges_empty_intervals_gaps_unknown_and_cleaning():
    rows = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -1, 3])
    m = sample(rows)
    np.testing.assert_array_equal(m.rows, rows)
    np.testing.assert_array_equal(m.fof, [-1, 0, 0, 0, 0, 0, 2, 2, 2, -1, 3, 3, -1, 0])
    np.testing.assert_array_equal(m.subhalo, [-1, 0, 0, 2, 2, -1, -1, 3, 3, -1, 4, -1, -1, 2])
    assert list(m.category) == [
        "outside",
        "central",
        "central",
        "satellite",
        "satellite",
        "diffuse",
        "diffuse",
        "central",
        "central",
        "outside",
        "unknown",
        "diffuse",
        "unknown",
        "satellite",
    ]
    assert np.flatnonzero(m.clean()).tolist() == [0, 1, 2, 5, 6, 7, 8, 9, 11]
    assert np.flatnonzero(m.clean(fof=0)).tolist() == [1, 2, 5]


def test_large_integer_offsets_no_allocation_by_family_size():
    start = 2**53 + 1
    m = particle_membership(
        [start - 1, start, start + 1, start + 2],
        family_size=start + 3,
        fof_offsets=[start],
        fof_lengths=[2],
        subhalo_offsets=[],
        subhalo_lengths=[],
        central_subhalos=[-1],
    )
    assert m.fof.tolist() == [-1, 0, 0, -1]
    assert m.category.tolist() == ["outside", "diffuse", "diffuse", "outside"]


@pytest.mark.parametrize(
    "values",
    [
        {"fof_lengths": [6, 0, 3, 2]},
        {"fof_lengths": [5, 0, 3, 3]},
        {"subhalo_lengths": [2, 0, 2, 3, 1]},
        {"subhalo_lengths": [2, 0, 4, 2, 1]},
        {"subhalo_lengths": [-1, 0, 2, 2, 1]},
        {"fof_offsets": [1, 6]},
        {"central_subhalos": [3, -1, 0, -1]},
        {"central_subhalos": [5, -1, 3, -1]},
        {"rows": [12]},
        {"rows": [-2]},
        {"rows": [1.0]},
        {"rows": [2**64 - 1]},
        {"fof_lengths": [2**64 - 1, 0, 3, 2]},
    ],
)
def test_invalid_catalogue(values):
    with pytest.raises(ValueError):
        sample(**({"rows": [1]} | values))


def test_gadget_catalogue_against_pynbody_group_arrays(subfind):
    fields = ["Offset", "Length", "SUB_Offset", "SUB_Length"]
    data = {name: [] for name in fields}
    path = Path(subfind.filename)
    for filename in sorted(path.parent.glob(f"{path.name}.*.hdf5")):
        with h5py.File(filename) as f:
            for name in fields:
                data[name].append(f["FOF/PartType1"][name][:])
    offsets, lengths, sub_offsets, sub_lengths = [np.concatenate(data[key]) for key in fields]
    fof = subfind.halos()
    props = fof.get_properties_all_halos()
    first = np.where(props["NsubPerHalo"] > 0, props["FirstSubOfHalo"], -1)
    m = particle_membership(
        np.arange(len(subfind.dm)),
        family_size=len(subfind.dm),
        fof_offsets=offsets,
        fof_lengths=lengths,
        subhalo_offsets=sub_offsets,
        subhalo_lengths=sub_lengths,
        central_subhalos=first,
    )
    np.testing.assert_array_equal(m.fof, fof.get_group_array(family=pynbody.family.dm))
    np.testing.assert_array_equal(m.subhalo, subfind.halos(subhalos=True).get_group_array(family=pynbody.family.dm))


def test_contamination_fractions_shell_edges_and_nearest_outside_profile():
    radii = SimArray([2000, 500, 1000, 500, 3000, 10000], "pc")
    mass = SimArray([1, 4, 2, 2, 2, 1], "1e10 Msol")
    low = [True, False, True, True, False, False]
    profile = zoom_contamination(radii, mass, low, [0, 1, 2, 3])
    assert profile.nearest_row == 3 and profile.nearest_radius.in_units("pc") == pytest.approx(500)
    np.testing.assert_allclose(profile.high_mass.in_units("1e10 Msol"), [4, 0, 2])
    np.testing.assert_allclose(profile.low_mass.in_units("1e10 Msol"), [2, 2, 1])
    np.testing.assert_allclose(profile.low_over_high, [0.5, np.nan, 0.5])
    np.testing.assert_allclose(profile.low_over_total, [1 / 3, 1, 1 / 3])
    outside = zoom_contamination(radii, mass, low, [4, 5])
    assert outside.nearest_row == 3 and np.isnan(outside.low_over_total[0])
    none = zoom_contamination([0], [1], [False], [0, 1])
    assert none.nearest_row is None and np.isnan(none.nearest_radius)
    assert none.low_over_total[0] == 0


@pytest.mark.parametrize(
    "values",
    [
        {"low_resolution": [1]},
        {"radii": [-1]},
        {"masses": [np.nan]},
        {"masses": [1, 2]},
        {"edges": [-1, 1]},
        {"radii": SimArray([1], "Msol")},
        {"low_resolution": np.ma.array([True], mask=True)},
    ],
)
def test_bad_contamination_inputs(values):
    options = {"radii": [0], "masses": [1], "low_resolution": [True], "edges": [0, 1]}
    with pytest.raises(ValueError):
        zoom_contamination(**(options | values))


def test_contamination_preserves_small_contributions_and_avoids_overflow_in_total():
    many = [2**54, *([1] * 1300)]
    profile = zoom_contamination(np.zeros(len(many)), many, np.ones(len(many), dtype=bool), [0, 1])
    assert float(profile.low_mass[0]) == float(sum(many))
    with np.errstate(over="raise"):
        huge = zoom_contamination([0, 0], [1.6e308, 8e307], [True, False], [0, 1])
    np.testing.assert_allclose(huge.low_over_total, [2 / 3], rtol=2e-16)


def test_parent_join_is_integer_only_preserves_many_to_one_and_unknown():
    big = 2**64 - 1
    particles = {"gas": [*range(11), big], "star": [big - 1]}
    result = map_tracer_parents(
        [big, big - 1, 1, 2], [big, big - 1, big, 45], particles, membership={"gas": sample(np.arange(12))}
    )
    assert [r.tracer_id for r in result] == [big, big - 1, 1, 2]
    assert [r.parent_id for r in result] == [big, big - 1, big, 45]
    assert [r.row for r in result] == [11, 0, 11, None]
    assert [r.family for r in result] == ["gas", "star", "gas", None]
    assert [r.category for r in result] == ["diffuse", "unknown", "diffuse", "unknown"]
    assert [r.fof for r in result] == [3, None, 3, None]
    with pytest.raises(ValueError, match="unique"):
        map_tracer_parents([1], [big], {"gas": [big], "star": [big]})
    with pytest.raises(ValueError):
        map_tracer_parents([1, 1], [0, 2], particles)
    with pytest.raises(ValueError):
        map_tracer_parents([1], [0.0], particles)
    with pytest.raises(ValueError):
        map_tracer_parents([1], [0], particles, membership={"gas": sample([1])})
