"""Counterfactual fields, exact stellar identities and closing endpoint budgets."""

from copy import deepcopy

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from scipy.spatial.transform import Rotation

from pynbodyext.calculate import ValueCodec
from pynbodyext.properties import (
    ParticleSample,
    ParticleTrajectories,
    RadialMigration,
    StellarKinematics,
    isochrone_potential,
    particle_trajectories,
    radial_migration,
)

BASE = 2**63 + 719


def stars(
    ids,
    radii,
    masses=None,
    births=None,
    *,
    fraction=1.0,
    center=(0, 0, 0),
    bulk=(0, 0, 0),
    axis=(0, 0, 1),
    rotation=None,
    model=None,
    clock="time",
):
    if model is None:
        model = isochrone_potential(1e11, 2)
    s = pynbody.new(star=len(ids))
    p = np.outer(radii, [1.0, 0, 0])
    v = np.outer(np.sqrt(-np.asarray(radii) * np.asarray(model.acceleration(p))[:, 0]) * fraction, [0.0, 1, 0])
    if rotation is not None:
        p, v = p @ rotation.T, v @ rotation.T
    s["pos"] = SimArray(p + center, "kpc")
    s["vel"] = SimArray(v + bulk, "km s^-1")
    s["mass"] = SimArray(np.ones(len(ids)) if masses is None else masses, "Msol")
    s["iord"] = np.asarray(ids, np.uint64) + BASE
    if births is not None:
        s["formed"] = SimArray(births, "Gyr" if clock == "time" else "1")
    return StellarKinematics(
        model,
        axis=axis,
        center=center,
        bulk_velocity=bulk,
        formation_kind=clock,
        formation_field="formed" if births is not None else None,
    )(s)


def measure(left, right, **kw):
    return radial_migration({2: left, 4: right}, times_gyr={2: 4.0, 4: 6.0}, edges=[0, 2, 4, 6], **kw)


@pytest.fixture
def pair():
    a = stars([0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 1, 4])
    b = stars(
        [2, 4, 3, 5, 1, 6], [5, 7, 4, 2, 1, 3], [2, 4, 3, 6, 1, 7], [3, 4, 1, 5, 2, 4], fraction=[1, 1, 0, 1, -1, 1]
    )
    return measure(a, b)


@pytest.mark.parametrize("coordinate", ["radius", "guiding_radius"])
def test_endpoint_matrix_matches_original_ids_after_bins_mix(coordinate):
    history = radial_migration(
        {
            1: stars([0, 1, 2, 3], [1, 2, 4, 5]),
            2: stars([0, 2, 1, 3], [1, 2, 4, 5]),
            3: stars([3, 2, 1, 0], [5, 4, 2, 1]),
        },
        edges=[0, 3, 6],
        times_gyr={1: 1, 2: 2, 3: 3},
    )
    span = history.compare(1, 3)
    assert span.continuous.all()
    ids = span.shared_ids[span.continuous]
    direct = span.matrix(coordinate, ids=ids).probability("mass_before")
    first, last = [step.matrix(coordinate, ids=ids).probability("mass_before") for step in history.intervals]
    product = first @ last
    np.testing.assert_array_equal(direct, np.eye(2))
    np.testing.assert_array_equal(product, np.full((2, 2), 0.5))
    # The two equal initial bin masses give the same final histogram in both calculations.
    np.testing.assert_array_equal([2, 2] @ direct, [2, 2] @ product)


@pytest.mark.parametrize("coordinate", ["radius", "guiding_radius"])
def test_cross_bin_mass_averaged_over_edge_positions(coordinate):
    left = stars([0, 1, 2, 3, 4], [0.25, 1.75, 4, 5, 3], [1, 3, 5, 7, 11])
    right = stars([2, 4, 1, 0, 3], [4, 2.25, 2.25, 1.25, 7.75], [9, 4, 5, 2, 1])
    step = measure(left, right).compare(2, 4)

    # Quarter-kpc radii make the eight midpoint shifts an exact quadrature
    # for a 2 kpc lattice. The offset by half a cell avoids all boundary ties.
    masses = []
    for shift in np.arange(0.125, 2, 0.25):
        cells = step.matrix(coordinate, edges=np.r_[0, np.arange(shift, 8, 2), 8])
        assert cells.outside.count == cells.invalid.count == 0
        masses.append([np.sum(a) - np.trace(a) for a in (cells.count, cells.mass_before, cells.mass_after)])

    # Expected fraction of shifts with at least one boundary between endpoints,
    # in the order of the five shared IDs at the later epoch.
    probability = np.array([0, 0.375, 0.25, 0.5, 1])
    expected = [probability.sum(), probability @ [5, 11, 3, 1, 7], probability @ [9, 4, 5, 2, 1]]
    np.testing.assert_allclose(np.mean(masses, axis=0), expected)
    assert np.ptp(np.asarray(masses)[:, 1]) > 0


def test_matching_births_counterrotation_matrices_and_extensive_budgets(pair):
    step = pair.intervals[0]
    assert step.shared_ids.dtype == np.uint64
    np.testing.assert_array_equal(step.shared_ids - BASE, [2, 4, 3, 1])
    np.testing.assert_array_equal(step.missing_ids - BASE, [0])
    np.testing.assert_array_equal(step.entered_ids - BASE, [6])
    np.testing.assert_array_equal(step.birth_ids - BASE, [5])
    assert step.total_before == 15 and step.total_after == 23
    assert step.total_before == step.mass_before.sum() + step.missing_mass
    assert step.total_after == step.mass_after.sum() + step.entered_mass + step.birth_mass
    assert step.delta("lz")[-1] < 0
    assert step.delta("guiding_radius")[-1] == pytest.approx(-1, abs=3e-6)
    assert np.isnan(step.delta("guiding_radius")[2])
    assert np.isfinite(step.delta("radius")).all()
    r = step.matrix("radius")
    np.testing.assert_array_equal(r.count, [[0, 0, 0], [1, 0, 1], [0, 0, 1]])
    assert r.outside.count == 1 and r.invalid.count == 0
    g = step.matrix()
    assert g.outside.count == 1 and g.invalid.count == 1
    for attr in ("count", "mass_before", "mass_after"):
        assert g[attr].sum() + g.outside[attr] + g.invalid[attr] == g.matched[attr]
        y = g.probability(attr)
        assert np.isnan(y[g[attr].sum(1) == 0]).all()
        np.testing.assert_allclose(y[g[attr].sum(1) > 0].sum(1), 1)
    for weight in ("count", "mass_before", "mass_after"):
        budget = step.budget(weight=weight)
        assert budget.radius.count == 4 and budget.guiding_radius.count == 3
        expected = np.average([2, 2, 0, -1], weights=None if weight == "count" else step[weight])
        assert budget.radius.mean == pytest.approx(expected)
    exchange = step.exchange()
    assert abs(exchange.residual) < 1e-9
    assert exchange.birth > 0 and exchange.entry > 0 and exchange.loss < 0 and exchange.mass_change != 0
    assert abs(step.exchange(ids=[BASE, BASE + 2, BASE + 5]).residual) < 1e-9
    assert np.isnan(step.budget(ids=[]).lz.mean)
    assert step.matrix(ids=[]).count.sum() == 0
    assert step.matrix(ids=[BASE + 1]).count.sum() == 1
    with pytest.raises(ValueError, match="unique"):
        step.budget(ids=[1, 1])


def test_cohorts_freeze_exact_ids_and_never_substitute_an_observed_radius(pair):
    age = pair.cohorts("age", SimArray([0, 2, 4, 6], "Gyr"))
    np.testing.assert_array_equal(age.groups[0] - BASE, [5])
    np.testing.assert_array_equal(age.groups[1] - BASE, [2, 4, 6])
    ids = pair.epochs[1]["ids"]
    z = pair.cohorts(
        "metallicity",
        [0, 0.1, 0.2],
        ids=ids[::-1],
        values=np.ma.array([0, 0.1, 0.2, 0.3, 0.1, 0.15], mask=[0, 0, 1, 0, 0, 0]),
    )
    np.testing.assert_array_equal(z.missing_ids - BASE, [5])
    np.testing.assert_array_equal(z.outside_ids - BASE, [3])
    with pytest.raises(ValueError, match="both"):
        pair.cohorts("birth_radius", [0, 10])
    birth = pair.cohorts("birth_radius", [0, 2, 4], ids=[BASE + 2, BASE + 1], values=SimArray([2000, 4000], "pc"))
    assert len(birth.missing_ids) == 4 and len(birth.groups[1]) == 2
    assert pair.intervals[0].matrix(ids=birth.groups[1]).matched.count == 2
    step = pair.intervals[0]
    assert sum(step.matrix(ids=g).mass_before.sum() for g in age.groups) == step.matrix().mass_before.sum()
    with pytest.raises(ValueError, match="unique"):
        pair.cohorts("custom", [0, 1], ids=[1, 1], values=[0, 1])


def test_pure_reference_change_and_pole_change_close_separately():
    a = stars([1, 2], [3, 5], fraction=0.8)
    b = deepcopy(a)
    b["potential"] = isochrone_potential(1.5e11, 2)
    step = measure(a, b).intervals[0]
    for key in ("radius", "guiding_radius", "lz", "jr", "jz"):
        np.testing.assert_allclose(step.delta(key), 0, atol=1e-10)
        np.testing.assert_allclose(step.delta(key, "axis_effect"), 0, atol=1e-10)
        np.testing.assert_allclose(step.delta(key, "potential_effect"), step.delta(key, "epoch"))
    assert (step.delta("guiding_radius", "epoch") < 0).all()
    b["axis"] = Rotation.from_euler("y", 18, degrees=True).apply([0, 0, 1])
    step = measure(a, b).intervals[0]
    assert step.axis_tilt == pytest.approx(18)
    assert (step.delta("lz", "axis_effect") < 0).all()
    for key in ("radius", "guiding_radius", "offset", "lz", "jr", "jz"):
        np.testing.assert_allclose(
            step.delta(key, "epoch"),
            step.delta(key) + step.delta(key, "axis_effect") + step.delta(key, "potential_effect"),
            atol=1e-11,
        )
    for ref in ("epoch", "tilted", "fixed"):
        np.testing.assert_allclose(
            step.delta("radius", ref), step.delta("guiding_radius", ref) + step.delta("offset", ref)
        )
    blocked = measure(a, b, max_axis_tilt="10 deg").intervals[0]
    assert np.isnan(blocked.delta("lz", "epoch")).all() and not blocked.comparable
    np.testing.assert_allclose(blocked.delta("lz"), 0)
    assert blocked.matrix(reference="tilted").invalid.count == 2
    with pytest.raises(ValueError, match="comparable"):
        blocked.exchange(reference="epoch")


def test_recenter_and_rotate_each_local_chart_back_into_common_coordinates():
    rot = Rotation.from_rotvec([0.7, 0.2, -1]).as_matrix()
    a = stars([0, 1], [3, 4], fraction=0.87, center=[1, 2, 3], bulk=[5, 0, -8])
    b = stars([0, 1], [3, 4], fraction=0.87, center=[4, 3, 0], bulk=[90, -5, -7], axis=rot[:, 2], rotation=rot)
    data = measure(a, b, orientations={2: np.eye(3), 4: rot.T}, reference=4)
    step = data.intervals[0]
    assert step.axis_tilt < 1e-10
    for name in ("radius", "guiding_radius", "lz", "jr", "jz"):
        for ref in ("epoch", "fixed", "tilted"):
            np.testing.assert_allclose(step.delta(name, ref), 0, atol=3e-10)
    with pytest.raises(ValueError, match="proper"):
        measure(a, b, orientations={2: np.eye(3), 4: -np.eye(3)})
    with pytest.raises(ValueError, match="every"):
        measure(a, b, orientations={2: np.eye(3)})
    b["axis"] = -a.axis
    flipped = measure(a, b).intervals[0]
    assert flipped.axis_tilt == 180 and not flipped.comparable


def test_gaps_reappearances_and_time_order(pair):
    a = stars([1, 2], [2, 4], births=[1.0, 1.0])
    b = stars([2], [4], births=[1.0])
    c = stars([2, 1], [4, 2], births=[1.0, 1.0])
    options = {"times_gyr": {2: 4, 3: 5, 4: 6}, "edges": [0, 8]}
    timeline = radial_migration({3: b, 4: c, 2: a}, **options)
    last = timeline.compare(2, 4)
    np.testing.assert_array_equal(last.continuous, [True, False])
    assert timeline.intervals[1].entered_ids.tolist() == [BASE + 1]
    with pytest.raises(ValueError, match="increasing"):
        timeline.compare(4, 2)
    broken = radial_migration({2: a, 3: None, 4: c}, **options)
    assert broken.intervals == (None, None) and broken.refs == (None,) * 3
    with pytest.raises(ValueError, match="gap"):
        broken.compare(2, 4)
    step = broken.compare(2, 4, allow_gaps=True)
    assert step.gap and not step.continuous.any()
    assert step.dt == pytest.approx(2)
    assert measure(a, c, max_snapshot_gap=1).intervals == (None,)
    c["formation"][1] = 2.0
    with pytest.raises(ValueError, match="Inconsistent"):
        radial_migration({2: a, 3: b, 4: c}, **options)
    c["formation"][1] = 5.0
    with pytest.raises(ValueError, match="earlier"):
        measure(stars([1, 2], [2, 3]), c)


def test_partial_support_empty_overlap_and_no_inferred_birth():
    left = stars([1, 2], [3.0, 5.0], fraction=[1.0, 3.0])
    right = stars([1, 2], [3.0, 5.0], fraction=1.0)
    step = measure(left, right).intervals[0]
    assert step.budget().lz.count == 2 and step.budget().jr.count == 1
    assert step.budget().joint.count == 1
    empty = measure(left, stars([4], [2.0])).intervals[0]
    assert not empty.birth_dates_available and empty.birth_mass == 0 and empty.entered_mass > 0
    assert empty.budget().joint.count == 0 and np.isnan(empty.budget().lz.rms)
    assert abs(empty.exchange().residual) < 1e-9
    assert np.isnan(empty.matrix().probability()).all()
    right["axis"] = np.full(3, np.nan)
    data = measure(left, right)
    assert data.epochs[1].epoch is None and data.epochs[1].fixed is not None
    step = data.compare(2, 4)
    assert not step.comparable and np.isnan(step.delta("lz", "epoch")).all()
    assert np.isfinite(step.delta("lz")).all()
    with pytest.raises(ValueError, match="no directed pole"):
        measure(left, right, reference=4)


def test_birth_scale_precision_external_age_catalogue_and_portable_samples():
    a = stars([1], [3.0], births=np.array([0.1], np.float32), clock="scale_factor")
    b = stars([1, 2, 3], [3.0, 4.0, 5.0], births=np.array([0.1, 0.3, 0.5], np.float32), clock="scale_factor")
    with pytest.raises(ValueError, match="scale_factors"):
        measure(a, b)
    with pytest.raises(ValueError, match="birth after"):
        measure(a, b, scale_factors={2: 0.3, 4: 0.49})
    h = measure(a, b, scale_factors={2: 0.3, 4: 0.5})
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(codec.encode(h))
    assert isinstance(restored, RadialMigration)
    np.testing.assert_array_equal(restored.intervals[0].entered_ids - BASE, [2])
    np.testing.assert_array_equal(restored.intervals[0].birth_ids - BASE, [3])
    with pytest.raises(ValueError, match="ages|Ages"):
        restored.cohorts("age", [0, 1])
    bins = restored.cohorts("age", [0, 1], values=SimArray([500, 1500], "Myr"), ids=b.ids[:2])
    assert bins.groups[0].tolist() == [BASE + 1] and bins.outside_ids.tolist() == [BASE + 2]
    for frame in (h.epochs[0], restored.epochs[0]):
        assert not np.shares_memory(frame.fixed.jr, frame.epoch.jr)
    a["mass"][:] = 100.0
    assert h.epochs[0].mass[0] == 1.0


def test_trajectories_periodic_recentering_and_clock_precision():
    tr = ParticleTrajectories(
        snapshots=(1, 2),
        ids=(BASE, BASE + 1, BASE + 2),
        id_field="iord",
        present=np.array([[True, True, False], [True, True, True]]),
        position=SimArray(
            [[[2.0, 0, 0], [3, 0, 0], [np.nan, 0, 0]], [[4.0, 0, 0], [5, 0, 0], [6, 0, 0]]], "kpc"
        ).in_units("pc"),
        velocity=SimArray(np.tile([[0, 120.0, 0]], (2, 3, 1)), "km s^-1"),
        fields={
            "mass": SimArray([[1.0, 1, np.nan], [0.8, 2.0, 3.0]], "Msol"),
            "aform": SimArray(np.array([[0.3, -1, np.nan], [0.3, 0.5, 0.3]], np.float32), "1"),
        },
        reasons=(None, None),
        refs=(None, None),
    )
    frames = {
        s: {
            "potential": isochrone_potential(1e11, 2),
            "axis": [0, 0, 1],
            "center": [98 + 2 * s - 1, 0, 0],
            "bulk_velocity": [0, 10, 0],
            "box_size": 100,
        }
        for s in (1, 2)
    }
    options = {"times_gyr": {1: 5, 2: 8}, "edges": [0, 5, 10], "scale_factors": {1: 0.3, 2: 0.5}}
    with pytest.raises(ValueError, match="track_frames"):
        radial_migration(tr, **options)
    h = radial_migration(tr, track_frames=frames, **options)
    step = h.intervals[0]
    assert step.birth_ids.tolist() == [BASE + 1] and step.entered_ids.tolist() == [BASE + 2]
    np.testing.assert_allclose(step.delta("radius"), 0)
    assert h.epochs[0].fixed.lz[0] == pytest.approx(330)
    assert step.missing_mass == 0 and step.mass_before[0] == 1
    tr.fields["mass"] = np.asarray(tr.fields["mass"])
    with pytest.raises(ValueError, match="units"):
        radial_migration(tr, track_frames=frames, **options)


@pytest.mark.parametrize("name,unit,target,scale", [("aform", "1", "1", 1.0), ("formation", "Myr", "Gyr", 1000.0)])
def test_restore_explicit_float32_birth_unit_after_particle_sample_promotion(name, unit, target, scale):
    sample = ParticleSample([1, 2, 3], fields={"mass": "Msol", name: target})
    s = pynbody.new(star=3)
    s["iord"] = np.arange(1, 4)
    s["pos"] = SimArray(np.outer([2, 4, 6], [1.0, 0, 0]), "kpc")
    s["vel"] = SimArray(np.tile([0, 120.0, 0], (3, 1)), "km s^-1")
    s["mass"] = SimArray(np.ones(3), "Msol")
    early, late = 0.30000001, 0.6
    s[name] = SimArray(np.array([early, early, 0.5]) * scale, unit).astype(np.float32)
    tr = particle_trajectories({1: sample(s[:1]), 2: sample(s)})
    assert tr.fields[name].dtype == np.float64
    frame = {"potential": isochrone_potential(1e11, 2), "axis": [0, 0, 1], "center": [0] * 3, "bulk_velocity": [0] * 3}
    clocks = {1: early, 2: late}
    options = {"times_gyr": clocks, "scale_factors": clocks, "edges": [0, 8], "track_frames": {1: frame, 2: frame}}
    automatic = radial_migration(tr, **options)
    assert automatic.intervals[0].entered_ids.tolist() == [2]
    assert automatic.intervals[0].birth_ids.tolist() == [3]
    frame["formation_single_unit"] = unit
    h = radial_migration(tr, **options)
    step = h.intervals[0]
    assert step.entered_ids.tolist() == [2] and step.birth_ids.tolist() == [3]
    assert h.epochs[0].formation_single_scale == pytest.approx(1 / scale)
    tr.fields[name][1, 2] = 0.500000001
    with pytest.raises(ValueError, match="float32"):
        radial_migration(tr, **options)


def test_invalid_timelines_identity_charts_and_options():
    a = stars([0, 1], [3, 4])
    with pytest.raises(ValueError, match="increasing"):
        radial_migration({1: a, 2: a}, times_gyr={1: 4, 2: 3}, edges=[0, 1])
    with pytest.raises(ValueError, match="nonnegative"):
        radial_migration({1: a}, times_gyr={1: 1}, edges=[-1, 2])
    with pytest.raises(ValueError, match="reference_axis"):
        measure(a, a, reference_axis=[0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        measure(a, a, radii=[0, 1])
    with pytest.raises(ValueError, match="max_axis_tilt"):
        measure(a, a, max_axis_tilt=140)
    for key, value, match in (
        ("ids", np.ones(2, int), "unique"),
        ("mass", np.ones(2), "units"),
        ("id_field", "other", "ID field"),
        ("mass", SimArray([1, -1], "Msol"), "nonnegative"),
    ):
        b = deepcopy(a)
        b[key] = value
        with pytest.raises(ValueError, match=match):
            measure(a, b)


@pytest.mark.parametrize("weight", ["mass_before", "mass_after", "count"])
def test_covariance_retains_common_support_and_cross_terms(pair, weight):
    step = pair.intervals[0]
    split = step.contributions(reference="fixed", weight=weight)
    assert split.terms == ("guiding_radius_fixed", "offset_fixed")
    assert split.support.count == 3 and split.matched.count == 4
    for name in ("guiding_radius", "radius", "lz", "jr", "jz", "offset"):
        for ref in ("fixed", "epoch"):
            current = step.contributions(name, reference=ref, weight=weight)
            use = current.valid
            w = None if weight == "count" else np.asarray(step[weight][use])
            observed = np.asarray(step.delta(name, ref))[use]
            centre = np.average(observed, weights=w)
            assert current.mean.sum() == pytest.approx(centre)
            assert current.total_mean == pytest.approx(centre)
            assert current.second_moment.sum() == pytest.approx(np.average(observed**2, weights=w))
            assert current.covariance.sum() == pytest.approx(np.average((observed - centre) ** 2, weights=w))
            assert float(current.total_rms) ** 2 == pytest.approx(current.second_moment.sum())
            assert float(current.total_std) ** 2 == pytest.approx(current.covariance.sum())
    missing = step.contributions(ids=[])
    assert missing.support.count == 0 and np.isnan(missing.second_moment).all()


def test_opposite_offsets_cancel_artificial_guiding_drift_on_common_support():
    a = stars([1, 2, 3], [2.0, 5.0, 8.0], fraction=[0.5, 0.8, 1.0])
    b = deepcopy(a)
    b["potential"] = isochrone_potential(2.1e11, 2)
    step = measure(a, b).intervals[0]
    split = step.contributions()
    assert split.mean[2] < 0 and split.mean[3] > 0
    assert split.covariance[2, 3] < 0 and split.total_rms == 0
    assert np.trace(split.covariance) > 0
    assert float(split.covariance.sum()) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        step.contributions(reference="axis_effect")


def test_pure_orbital_excursion_has_no_exchange_or_heating():
    m = isochrone_potential(1e11, 2)
    start = stars([0, 2], [4.0, 6.0], fraction=[0.55, 0.67])
    track = m.integrate(start.position, start.velocity, method="dop853", dt=1.0, steps=33, rtol=1e-12)
    stop = deepcopy(start)
    stop["position"] = track.position[-1]
    stop["velocity"] = track.velocity[-1]
    step = measure(start, stop).intervals[0]
    assert np.all(abs(step.delta("radius")) > 0.4)
    for name in ("guiding_radius", "jr", "jz", "lz"):
        np.testing.assert_allclose(step.delta(name), 0, atol=2e-8)
    np.testing.assert_allclose(step.delta("offset"), step.delta("radius"), atol=2e-8)
    assert abs(step.exchange().carried) < 1e-7


def test_recorded_birth_positions_wrap_centres_and_preserve_sampling_limits():
    a = stars([1], [4.0], births=[3.0], center=[99, 0, 0])
    b = stars([1, 2, 3, 4, 5], [4.0, 4.0, 4.0, 4.0, 4.0], births=[3.0, 5.0, 6.0, 4.0, 5.0], center=[1, 0, 0])
    h = measure(a, b)
    params = {
        "ids": b.ids[:4][::-1],
        "position": SimArray([[2000, 0, 0], [3000, 0, 0], [4000, 0, 3000], [1000, 0, 0]], "pc"),
        "box_size": "100 kpc",
        "space": "physical",
    }
    birth = h.birth_radii(**params)
    np.testing.assert_array_equal(birth.reason, [2, 0, 0, 0, 1])
    np.testing.assert_allclose(birth.radius, [np.nan, 4.0, 2.0, 3.0, np.nan])
    assert birth.duration[1] == 2 and birth.duration[2] == 0
    groups = h.cohorts("birth_radius", [0.0, 3.0, 4.0], ids=birth.ids, values=birth.radius)
    assert len(groups.missing_ids) == 2 and groups.groups[0].tolist() == [BASE + 3]
    assert h.birth_radii(**params, max_interval="1900 Myr").reason[1] == 6
    gap = radial_migration({2: a, 3: None, 4: b}, times_gyr={2: 4, 4: 6}, edges=[0, 4, 9])
    np.testing.assert_array_equal(gap.birth_radii(**params).reason, [2, 3, 0, 0, 1])
    b["axis"] = -a.axis
    assert measure(a, b).birth_radii(**params).reason[1] == 5
    b["axis"] = np.full(3, np.nan)
    assert measure(a, b).birth_radii(**params).reason[1] == 4
    with pytest.raises(ValueError, match="physical"):
        h.birth_radii(b.ids, b.position, space="comoving")


def test_comoving_birth_clocks_frozen_precision_and_peculiar_velocity_hermite():
    from pynbodyext.kernels.orbit_units import KPC_PER_MYR

    a = stars(
        [1],
        [1],
        births=np.array([0.3], np.float32),
        clock="scale_factor",
        center=[3.0, 0, 0],
        bulk=[0.3 * 4 / (2000 * KPC_PER_MYR), 0, 0],
    )
    b = stars([1, 2], [1, 2], births=np.array([0.3, 0.4], np.float32), clock="scale_factor", center=[5.0, 0, 0])
    h = measure(a, b, scale_factors={2: 0.3, 4: 0.5})
    params = {"ids": b.ids, "position": [[12.0, 0, 0], [16.0, 0, 0]], "space": "comoving"}
    time = SimArray([4000.0002, 5000.0], "Myr")
    result = h.birth_radii(**params, interpolation="hermite", times_gyr=time)
    assert result.lower_index.tolist() == [0, 0] and result.upper_index.tolist() == [0, 1]
    np.testing.assert_allclose(result.radius, [0.6, 2.2])
    np.testing.assert_allclose(result.center_correction, [0, 0.2])
    linear = h.birth_radii(**params)
    np.testing.assert_allclose(linear.radius, [0.6, 2.4])
    with pytest.raises(ValueError, match="times_gyr"):
        h.birth_radii(**params, interpolation="hermite")
    for clock in ([3, 5], [4, 7]):
        with pytest.raises(ValueError, match="disagree"):
            h.birth_radii(**params, times_gyr=clock)
    with pytest.raises(ValueError, match="unique"):
        h.birth_radii([0, 0], b.position, space="comoving")


def test_birth_positions_require_unique_periodic_images():
    a = stars([1], [2], births=[4.0])
    b = stars([2], [3], births=[5.0], center=[50.0, 0, 0])
    result = measure(a, b).birth_radii(b.ids, [[2.0, 0, 0]], space="physical", box_size=100)
    assert result.reasons[result.reason[0]] == "ambiguous_image" and np.isnan(result.radius[0])
