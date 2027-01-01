"""Endpoint mass accounting and limits on evidence for stellar transport."""

import numpy as np
import pytest
from pynbody.array import SimArray
from stellar_helpers import field, measured, planted, tracers

from pynbodyext.calculate import ValueCodec
from pynbodyext.properties import ComponentTransition, StellarKinematics, compare_components, component_history


def examples():
    first = measured([0.72, 0.83, 0.22, -0.8, 0.05], mass=[3.0, 2.0, 8.0, 1.0, 11.0])
    last = measured([0.4, 0.72, 0.98, 0.85, -0.99, 0.4], mass=[1.0, 2.5, 4.0, 7.0, 1.0, 5.0])
    last["ids"] = first.ids[0] + np.array([1, 0, 9, 2, 3, 7], dtype=np.uint64)
    last["formation"] = SimArray([500.0, 400.0, 1500.0, 1000.0, 750.0, 1000.0], "Myr")
    a = first.decompose("circularity")
    b = last.decompose("circularity", disk_cut=0.8)
    return a, b


def history(a, b, **options):
    return component_history({4: b, 3: a}, times_gyr={3: 1.0, 4: 2.0}, **options)


def test_exact_disjoint_budget_with_mass_loss_new_stars_and_reclassification():
    a, b = examples()
    h = history(a, b, confirmed_transfers={(3, 4): [int(a.ids[2])]})
    assert h.snapshots == (3, 4)
    assert h.names == ("spheroid", "disk", "counter_disk", "unclassified")
    np.testing.assert_allclose(h.mass, [[19.0, 5.0, 1.0, 0.0], [8.5, 11.0, 1.0, 0.0]])
    step = h.intervals[0]
    assert step.count.sum() == 4
    np.testing.assert_array_equal(step.shared_ids, b.ids[[0, 1, 3, 4]])
    np.testing.assert_array_equal(step.ids_for("candidate"), a.ids[[1]])
    np.testing.assert_array_equal(step.ids_for("reclassified"), a.ids[[0]])
    np.testing.assert_array_equal(step.ids_for("confirmed"), a.ids[[2]])
    np.testing.assert_array_equal(step.ids_for("stable"), a.ids[[3]])
    np.testing.assert_array_equal(step.missing_ids, a.ids[[4]])
    np.testing.assert_array_equal(step.birth_ids, b.ids[[2]])
    np.testing.assert_array_equal(step.entered_ids, b.ids[[5]])
    np.testing.assert_allclose(step.mass_before.sum(axis=1) + step.missing_mass, h.mass[0])
    np.testing.assert_allclose(step.mass_after.sum(axis=0) + step.entered_mass + step.birth_mass, h.mass[1])
    np.testing.assert_allclose(step.change, h.mass[1] - h.mass[0])
    np.testing.assert_allclose(step.mass_before[1, 0], 5.0)
    np.testing.assert_allclose(step.mass_after[1, 0], 3.5)
    np.testing.assert_array_equal(step.count_by_state.sum(axis=0), step.count)
    np.testing.assert_allclose(step.mass_before_by_state.sum(axis=0), step.mass_before)
    np.testing.assert_allclose(step.mass_after_by_state.sum(axis=0), step.mass_after)
    assert step.mass_before_by_state[step.states.index("confirmed"), 0, 1] == 8.0
    assert step.mass_after_by_state[step.states.index("reclassified"), 1, 0] == 2.5
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(step))
    assert isinstance(saved, ComponentTransition)
    np.testing.assert_array_equal(saved.ids_for("confirmed"), a.ids[[2]])


def test_comparison_is_label_change_only_and_undated_entries_are_not_births():
    a, b = examples()
    same = compare_components(a, b)
    assert len(same.ids_for("reclassified")) == 3 and not len(same.ids_for("candidate"))
    assert not len(same.birth_ids)
    b.features["formation"] = None
    step = history(a, b).intervals[0]
    assert not step.birth_dates_available and not len(step.birth_ids)
    assert len(step.entered_ids) == 2 and len(step.ids_for("confirmed")) == 0
    with pytest.raises(ValueError, match="pure refit"):
        history(a, b, confirmed_transfers={(3, 4): [int(a.ids[0])]})
    with pytest.raises(ValueError, match="adjacent"):
        history(a, b, confirmed_transfers={(3, 7): [int(a.ids[0])]})
    with pytest.raises(ValueError, match="integer snapshot"):
        history(a, b, confirmed_transfers={(3.0, 4): [int(a.ids[0])]})


def test_gap_stops_comparison_but_keeps_later_observations():
    a, b = examples()
    frames = {1: a, 2: None, 3: a, 6: b, 7: b}
    # A gap prevents a transition measurement, but an ID already present at
    # 0.5 Gyr cannot be assigned a birth at 1 Gyr on reappearance.
    with pytest.raises(ValueError, match="earlier observation"):
        component_history(frames, times_gyr={1: 0.5, 3: 1.0, 6: 2.0, 7: 3.0}, max_snapshot_gap=1)
    h = component_history(frames, times_gyr={1: 1.0, 3: 1.5, 6: 2.0, 7: 3.0}, max_snapshot_gap=1)
    assert h.reasons == (None, "missing", None, "snapshot_gap", None)
    assert h.intervals[:3] == (None, None, None)
    assert h.intervals[3].count.sum() == len(b.ids)
    assert np.isnan(h.mass[1]).all() and np.isfinite(h.mass[3]).all()
    assert np.isfinite(h.expected_mass[3]).all() and np.isnan(h.times[1])
    codec = ValueCodec(portable_only=True)
    reopened = codec.decode(codec.encode(h))
    assert reopened.refs == h.refs and reopened.reasons == h.reasons
    assert reopened.epoch_info[1] is None and reopened.epoch_info[0]["method"] == "circularity"
    assert reopened.epoch_info[3]["settings"]["disk_cut"] == 0.8
    a.features.axis[:] = 0
    np.testing.assert_array_equal(h.epoch_info[0]["axis"], [0, 0, 1])
    a.features.axis[2] = 1
    np.testing.assert_allclose(reopened.mass, h.mass, equal_nan=True)
    with pytest.raises(ValueError, match="increasing"):
        component_history({3: a, 4: b}, times_gyr={3: 1, 4: 1})


def test_formation_scale_precision_and_exact_boundaries_after_persistence():
    # The earlier clock rounds UP in a float32 snapshot column.
    clock = 0.596619407235837
    rounded = np.float32(clock)
    assert float(rounded) > clock
    early = tracers([0.76])
    late = tracers([0.76, 0.4, 0.4, 0.4])
    early["aform"] = np.array([rounded], dtype=np.float32)
    late["aform"] = np.array([rounded, rounded, np.nextafter(rounded, np.float32(1.0)), 0.75], dtype=np.float32)
    plan = StellarKinematics(field(), formation_field="aform", formation_kind="scale_factor")
    codec = ValueCodec(portable_only=True)
    a, b = (codec.decode(codec.encode(plan(sim).decompose("circularity"))) for sim in (early, late))
    assert a.features.formation.dtype == np.float32
    step = history(a, b, scale_factors={3: clock, 4: 0.75}).intervals[0]
    np.testing.assert_array_equal(step.entered_ids, b.ids[[1]])
    np.testing.assert_array_equal(step.birth_ids, b.ids[[2, 3]])
    with pytest.raises(ValueError, match="scale_factors"):
        history(a, b)
    with pytest.raises(ValueError, match="increasing"):
        history(a, b, scale_factors={3: 0.7, 4: 0.6})
    b.features.formation[0] = 0.7
    with pytest.raises(ValueError, match="shared ID"):
        history(a, b, scale_factors={3: clock, 4: 0.75})


def test_invalid_and_reversed_axes_cannot_establish_fixed_classifier_motion():
    a, b = examples()
    b.features["axis"] = np.array([0.0, np.sqrt(0.75), 0.5])
    tilted = history(a, b).intervals[0]
    assert "axis_tilt" in tilted.warnings and len(tilted.ids_for("ambiguous")) == 3
    allowed = history(a, b, max_axis_tilt="60 deg").intervals[0]
    assert len(allowed.ids_for("candidate")) == 2
    with pytest.raises(ValueError, match="max_axis_tilt"):
        history(a, b, max_axis_tilt=91)
    b.features["axis"] = np.array([0.0, 0.0, -1.0])
    step = history(a, b).intervals[0]
    assert "incompatible_axes" in step.warnings and len(step.ids_for("ambiguous")) == 3
    b.features.valid[0] = False
    b = b.features.decompose("circularity")
    step = history(a, b).intervals[0]
    assert len(step.ids_for("unclassified")) == 1 and step.count[:, -1].sum() == 1


def test_histogram_redraw_is_not_stellar_transport():
    f = measured([-0.23] * 20 + [0.23] * 50)
    a = f.decompose("abadi", seed=2)
    b = f.decompose("abadi", seed=3)
    step = history(a, b).intervals[0]
    assert len(step.ids_for("reclassified")) > 0 and len(step.ids_for("candidate")) == 0
    assert "sample_dependent_assignment" in step.warnings
    np.testing.assert_allclose(step.change, 0.0)


def test_single_precision_birth_clock_in_original_time_units_and_reused_ids():
    time = 0.59661942244
    tick = np.float32(1000 * time)
    assert float(tick) / 1000 > time
    early, late = tracers([0.86]), tracers([0.86, 0.72, 0.90])
    early["tform"] = SimArray(np.array([tick], dtype=np.float32), "Myr")
    late["tform"] = SimArray(np.array([tick, tick, np.nextafter(tick, np.float32(1000))], dtype=np.float32), "Myr")
    plan = StellarKinematics(field(), formation_field="tform")
    a, b = [plan(s).decompose("poles") for s in (early, late)]
    h = component_history({3: a, 4: b}, times_gyr={3: time, 4: 2.0})
    np.testing.assert_array_equal(h.intervals[0].entered_ids, b.ids[[1]])
    np.testing.assert_array_equal(h.intervals[0].birth_ids, b.ids[[2]])
    b.features.formation[0] = 0.56
    with pytest.raises(ValueError, match="shared ID"):
        history(a, b)


def test_no_common_ids_and_custom_membership_partitions():
    a, b = examples()
    b.features["ids"] = b.ids + 200
    step = history(a, b).intervals[0]
    assert not step.count.sum() and step.mass_before_by_state.shape == (6, 4, 4)
    assert len(step.missing_ids) == 5
    c = a.features.with_membership(["inner", "outer"], np.tile([1.0, 0.0], (len(a.ids), 1)), rule="v1")
    d = a.features.with_membership(["outer", "inner"], np.tile([1.0, 0.0], (len(a.ids), 1)), rule="v2")
    changed = history(c, d).intervals[0]
    assert len(changed.ids_for("reclassified")) == 5
    assert changed.mass_after[0, 1] == a.features.mass.sum()


def test_gmm_statistical_clusters_have_distinct_identity_and_merge_ambiguity():
    f, _, _ = planted(60)
    a = f.decompose(n_components=5, seed=3)
    b = f.decompose(n_components=5, seed=3)
    reverse = np.arange(5)[::-1]
    b["cluster_labels"] = reverse[b.cluster_labels]
    b["cluster_probabilities"] = b.cluster_probabilities[:, reverse]
    for name in ("groups", "priors", "means", "centers", "covariance"):
        b.model[name] = b.model[name][reverse]
    same = compare_components(a, b)
    np.testing.assert_array_equal(same.cluster_match, reverse)
    assert not same.cluster_ambiguous.any()
    assert len(same.ids_for("stable")) == len(a.ids)
    merged = f.decompose(n_components=1)
    step = history(a, merged).intervals[0]
    assert (step.cluster_match == -1).sum() == 4 and step.cluster_ambiguous.all()
    assert not len(step.ids_for("candidate"))
    assert len(step.ids_for("reclassified")) > 0


def test_shared_restart_agreement_orders_ids_and_filters_without_changing_mass_budgets():
    rng = np.random.default_rng(4)
    x = np.column_stack((rng.normal(0.53, 0.245, 300), rng.uniform(-0.9, -0.5, 300), rng.uniform(0.01, 0.3, 300)))
    f = measured(*x.T)
    f.ids[:] = rng.permutation(f.ids)
    f.valid[5] = False
    order = rng.permutation(len(x))
    other = measured(*x[order].T)
    other.ids[:] = f.ids[order]
    other.epsilon[::2] -= 0.25
    a = f.decompose(n_components=3, fit_limit=100)
    b = other.decompose(n_components=3, fit_limit=100, seed=8)
    h = history(a, b)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(h))
    np.testing.assert_array_equal(saved.epoch_info[0]["restart_disagreement"], a.search["restart_disagreement"])
    step = saved.intervals[0]
    expected = np.minimum(a.search["restart_agreement"][order], b.search["restart_agreement"])
    np.testing.assert_array_equal(step.restart_agreement, expected)
    assert np.any(expected < 1) and np.isnan(expected).sum() == 1
    for idx, state in enumerate(step.states):
        np.testing.assert_array_equal(
            step.ids_for(state, min_agreement=1), b.ids[(step.state == idx) & (expected == 1)]
        )
    assert step.count.sum() == len(x)
    assert step.mass_after.sum() == len(x)
    assert len(step.ids_for("unclassified")) == 1 and not len(step.ids_for("unclassified", min_agreement=0.5))
    with pytest.raises(ValueError, match="min_agreement"):
        step.ids_for("stable", min_agreement=1.01)
    one = history(a, other.decompose(n_components=3, restarts=1)).intervals[0]
    assert one.restart_agreement is None
    with pytest.raises(ValueError, match="both endpoints"):
        one.ids_for("candidate", min_agreement=1)


def test_saved_signed_rule_must_reproduce_its_earlier_decisions():
    a, b = examples()
    a.settings["disk_cut"] = 0.99
    with pytest.raises(ValueError, match="reproduced"):
        history(a, b)


@pytest.mark.parametrize(
    "damage",
    ["groups", "priors", "covariance", "membership", "confidence", "means", "cluster", "agreement", "fractions"],
)
def test_corrupt_saved_model_cannot_be_applied_as_a_frozen_decision(damage):
    f, _, _ = planted(40)
    a = f.decompose(n_components=5, seed=3)
    b = f.decompose(n_components=5, seed=3)
    if damage == "groups":
        a.model["groups"][0] = -1
    if damage == "priors":
        a.model["priors"][0] = np.nan
    if damage == "covariance":
        a.model["covariance"][0, 0, 0] = -1
    if damage == "membership":
        a.model["groups"][:] = 0
    if damage == "confidence":
        a.assigned_probability[0] = np.nan
    if damage == "means":
        a.model["means"][:] = a.model["means"][0]
    if damage == "cluster":
        a.cluster_labels[0] = (a.cluster_labels[0] + 1) % 5
    if damage == "agreement":
        a.search["restart_agreement"][0] = 0.57
    if damage == "fractions":
        a.search["restart_disagreement"][a.search["winner"]] = 0.1
    with pytest.raises(ValueError):
        history(a, b)


@pytest.mark.parametrize("damage", ["mass", "duplicate", "label", "field", "probability", "formation", "axis"])
def test_damaged_detached_measurements_fail_before_tracking(damage):
    a, b = examples()
    if damage == "mass":
        b.features.mass[1] = -1
    if damage == "duplicate":
        b.ids[0] = b.ids[1]
    if damage == "label":
        b.labels[0] = 25
    if damage == "field":
        b.features["id_field"] = "different"
    if damage == "probability":
        b.probabilities[0, 0] = np.nan
    if damage == "formation":
        b.features.formation[-1] = 3000.0
    if damage == "axis":
        b.features["axis"] = np.zeros(3)
    with pytest.raises(ValueError):
        history(a, b)
