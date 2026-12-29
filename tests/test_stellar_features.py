"""Checks independent of any component classifier."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from stellar_helpers import GM, field, tracers

from pynbodyext.calculate import CalculatorBase, ValueCodec
from pynbodyext.extensions.properties.potential import PotentialExpansion
from pynbodyext.extensions.properties.stellar import StellarKinematics
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.kernels.circularity import lookup
from pynbodyext.kernels.orbit_units import SPEED, vectors
from pynbodyext.properties import fit_cylindrical_potential, fit_potential
from pynbodyext.util.camera import orientation_basis


def test_hernquist_features_match_the_same_energy_and_live_in_physical_units():
    r = np.geomspace(0.01, 120, 1001)
    eps = np.linspace(-0.9, 0.9, len(r))
    sim = tracers(eps, r, 0.35)
    result = StellarKinematics(field(), axis=(0, 0, 9))(sim)
    assert result.valid.all()
    assert result.ids.dtype == np.uint64 and result.ids[0] == 2**63 + 5
    np.testing.assert_allclose(result.energy, -GM / (r + 2) + 0.5 * GM * r / (r + 2) ** 2, rtol=1e-13)
    np.testing.assert_allclose(result.j, np.cross(sim["pos"], sim["vel"]), rtol=1e-13)
    np.testing.assert_allclose(result.jc, r * np.sqrt(GM * r) / (r + 2), rtol=2e-6)
    np.testing.assert_allclose(result.circular_radius, r, rtol=2e-6)
    np.testing.assert_allclose(result.epsilon, eps, atol=2e-6)
    np.testing.assert_allclose(result.jp_over_jc, 0.35, atol=2e-6)
    assert result.energy.units == units.Unit("km^2 s^-2")
    assert result.jc.units == units.Unit("kpc km s^-1")
    assert result.energy_fraction.min() == pytest.approx(-1)


def test_local_speed_is_different_on_an_eccentric_orbit_and_escape_is_not_a_disk():
    sim = tracers([1.0, 1.0, 1.0])
    sim["vel"] *= np.array([0.5, 1.0, 3.0])[:, None]
    f = StellarKinematics(field(), axis=(0, 0, 1))(sim)
    np.testing.assert_allclose(f.epsilon_local, [0.5, 1, 3], atol=2e-6)
    assert f.epsilon[0] > 0.6 and f.epsilon[1] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(f.epsilon[2]) and f.reasons[f.reason[2]] == "unbound"


def test_mixed_units_periodic_shift_rotation_and_portable_replay():
    sim = tracers([0.8, 1.0, 0.1], [1.0, 2.0, 5.0])
    sim.properties.update(a=0.5, h=0.7)
    p = np.roll(np.asarray(sim["pos"]), 1, axis=1)
    v = np.roll(np.asarray(sim["vel"]), 1, axis=1)
    sim["pos"].units, sim["vel"].units = "pc a h^-1", "m s^-1"
    sim["pos"][:] = np.remainder(p + 9, 10) * 1400
    sim["vel"][:] = (v + [3, 4, 5]) * 1000
    original = sim["pos"].copy()
    calc = StellarKinematics(
        field(),
        center=SimArray([9000.0, 9000.0, 9000.0], "pc"),
        bulk_velocity=(3, 4, 5),
        axis=(1.0, 0.0, 0.0),
        aperture="3000 pc",
        box_size=10,
    )
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(replay(sim)))
    np.testing.assert_allclose(result.position, p[:2], atol=1e-11)
    np.testing.assert_allclose(result.epsilon, [0.8, 1], atol=1e-6)
    np.testing.assert_array_equal(sim["pos"], original)
    assert len(result.orbits(result.ids[::-1], dt=0.02, steps=32).position) == 33
    with pytest.raises(ValueError, match="IDs"):
        result.orbits([6], dt=1, steps=3)


def test_shared_plane_preserves_a_tilted_disk_with_nontrivial_north_and_velocity_units():
    direction = np.array([1.0, -3.0, 2.0])
    normal, u, v = orientation_basis(direction * 1e250, north=[2, 1, 3])
    rotation = np.array([u, v, normal])
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(np.cross(u, v), direction / np.sqrt(14), atol=1e-15)
    sim = tracers([0.93, 0.88, -0.72], polar=0.12)
    sim["pos"][:] = np.asarray(sim["pos"]) @ rotation
    reference = np.asarray(sim["vel"]) @ rotation
    sim["vel"].units = "m s^-1"
    sim["vel"][:] = reference * 1000
    np.testing.assert_allclose(vectors(sim["vel"], SPEED, "velocity"), reference)
    f = StellarKinematics(field(), axis=direction)(sim)
    np.testing.assert_allclose(f.epsilon, [0.93, 0.88, -0.72], atol=2e-6)
    np.testing.assert_allclose(f.jp_over_jc, 0.12, atol=2e-6)
    with pytest.raises(ValueError, match="North"):
        orientation_basis(direction, north=direction)


def test_spin_cancellation_tilt_and_opposite_disks():
    sim = tracers([-1.0, 1.0] * 100)
    weak = StellarKinematics(field())(sim)
    assert "weak_spin" in weak.warnings and not weak.valid.any()
    assert np.isnan(weak.axis).all() and np.isnan(weak.jz).all()
    np.testing.assert_allclose(weak.poles["eigenvalues"], [1, 0, 0])
    np.testing.assert_allclose(weak.poles["fractions"], [0.5, 0.5])
    assert "opposed_poles" in weak.warnings
    fixed = StellarKinematics(field(), axis=(0, 0, 1))(sim)
    assert fixed.valid.all() and "counter_rotation" in fixed.warnings
    assert fixed.diagnostics["retrograde_fraction"] == pytest.approx(0.5)
    tilted = StellarKinematics(field(), axis=(0, 1, 0))(sim)
    np.testing.assert_allclose(tilted.epsilon, 0.0, atol=1e-9)
    assert "inclined_motion" in tilted.warnings
    assert "radial_motion" in StellarKinematics(field(), axis=(0, 0, 1))(tracers([0.0] * 10)).warnings


def test_nonaxisymmetric_reference_uses_ring_average_and_reports_unresolved_modes():
    model = fit_potential([[1, 0, 0], [-1, 0, 0]], [5e10, 5e10], scale_radius=1, lmax=2, nmax=0)
    sim = tracers(np.ones(30))
    sim["pos"][:] = [2, 0, 0]
    sim["vel"][:] = [0, 180, 0]
    f = StellarKinematics(model)(sim)
    assert f.valid.all() and {"nonaxisymmetric_field", "strong_m2"}.issubset(f.warnings)
    assert f.diagnostics["a2"] == pytest.approx(1.0)
    # Independent finite differences on a densely sampled ring at an intermediate knot.
    k = np.argmin(np.abs(np.asarray(f.curve["radius"]) - 2.0))
    r = float(f.curve["radius"][k])
    t = np.linspace(0.0, 2 * np.pi, 513, endpoint=False)
    dirs = np.column_stack((np.sin(t), np.cos(t), np.zeros(len(t))))
    lo, mid, hi = (np.asarray(model.compile(backend="numpy")(u * dirs)[0]).mean() for u in (r - 1e-5, r, r + 1e-5))
    vc2 = r * (hi - lo) / 2e-5
    assert float(f.curve["energy"][k]) == pytest.approx(mid + 0.5 * vc2, rel=1e-8)
    assert "angular_aliasing" in StellarKinematics(model, nphi=4)(sim).warnings
    with pytest.raises(ValueError, match="nphi"):
        StellarKinematics(fit_potential([[1, 0, 0]], [1e10], lmax=4), nphi=4)(sim)
    # Stored orbit checks cannot change when a caller mutates the input coefficients.
    model.components[0]["coefficients"][:] = 0
    assert np.any(f.potential.components[0]["coefficients"])


def test_frequency_checks_use_query_order_and_known_circular_orbits():
    f = StellarKinematics(field())(tracers([1.0, 1.0], [2.0, 3.0]))
    omega = np.asarray(f.orbits(f.ids[::-1], dt=0.5, steps=2048).frequency_map().omega)
    truth = np.sqrt(GM / np.array([3.0, 2.0])) / [5, 4]
    np.testing.assert_allclose(omega[:, :2], np.column_stack((truth, truth)), rtol=4e-4)
    assert np.isnan(omega[:, 2]).all()


def test_eccentric_tracers_require_resolved_pericentre_passages():
    sim = tracers([0.02, 0.06], [0.9, 2.0])
    f = StellarKinematics(field(), axis=(0, 0, 1))(sim)
    assert "radial_motion" in f.warnings
    adaptive = f.orbits(f.ids, dt=0.5, steps=1024, method="dop853")
    assert adaptive.method == "dop853" and np.min(adaptive.accepted_dt) < 0.05
    assert np.max(adaptive.max_relative_error) < 1e-6
    np.testing.assert_allclose(adaptive.energy[0], f.energy, rtol=1e-12)


def test_degenerate_poles_and_radial_motion_do_not_define_a_preferred_orientation():
    sim = tracers([1.0] * 6)
    sim["pos"][:] = np.roll(np.tile(np.eye(3), (2, 1)), 1, axis=1)
    sim["vel"][:] = 100 * np.roll(np.vstack((np.eye(3), -np.eye(3))), 2, axis=1)
    f = StellarKinematics(field())(sim)
    np.testing.assert_allclose(f.poles["eigenvalues"], 1 / 3)
    assert f.poles["coverage"] == 1 and np.isnan(f.poles["axis"]).all()
    assert "opposed_poles" not in f.warnings and not f.valid.any()
    radial = StellarKinematics(field())(tracers([0.0] * 200))
    assert not radial.valid.any() and radial.poles["coverage"] == 0


def test_no_interpolation_across_a_turn_gap_or_absent_solution():
    curve = {
        "energy": np.array([-6.0, -2.0, -4.0, -1.0, np.nan, 1.0, 2.0]),
        "jc": np.array([1.0, 2.0, 1.0, 4.0, np.nan, 5.0, 6.0]),
        "radius": np.arange(1.0, 8.0),
    }
    jc, rc, local, ambiguous = lookup(curve, np.array([-7.0, -5.0, -3.0, -1.0, 0.0, 2.0]), np.arange(1.0, 7.0))
    np.testing.assert_allclose(jc, [np.nan, 1.25, np.nan, 4.0, np.nan, 6.0], equal_nan=True)
    assert ambiguous.tolist() == [False, False, True, False, False, False]
    assert np.isnan(local[4]) and np.isnan(rc[2])
    sim = tracers([1.0], [10.0])
    f = StellarKinematics(field(), radii=[1, 2, 3])(sim)
    assert f.reasons[f.reason[0]] == "no_circular_orbit"


def test_bounded_field_does_not_discard_a_covered_particle():
    from native_helpers import require_native

    require_native()
    sim = tracers([1.0, 1.0, 1.0], [1.0, 2.0, 7.0])
    sim["pos"][1, 2] = 3.0
    model = fit_cylindrical_potential(
        [[0.0, 0.0, 0.0]],
        [1e11],
        radii=np.linspace(0, 5, 51),
        heights=np.linspace(-1, 1, 31),
        softening=0.5,
        mmax=0,
        nphi=1,
        threads=1,
    )
    f = StellarKinematics(model, axis=(0, 0, 1))(sim)
    assert np.isfinite(f.energy[0]) and np.isnan(f.energy[1:]).all()
    assert f.reason[1:].tolist() == [1, 1]
    assert np.isnan(f.epsilon_local[1:]).all()


def test_tracer_filter_does_not_narrow_the_source_or_remove_wind_mass():
    sim = pynbody.new(gas=3, dm=7, star=5)
    sim["pos"] = SimArray(np.random.default_rng(6).normal(size=(15, 3)), "kpc")
    sim["mass"] = SimArray(np.arange(1.0, 16.0) * 1e9, "Msol")
    sim["vel"] = SimArray(np.ones((15, 3)), "km s^-1")
    sim.star["iord"] = np.array([6, 7, 8, 9, 11], dtype=np.int64)
    sim.star["aform"] = np.array([-1.0, 0.1, 0.2, 0.3, 0.4])
    calc = StellarKinematics(
        selection=FamilyFilter("star") & Sphere("30 kpc"),
        formation_field="aform",
        formation_kind="scale_factor",
        axis=(0, 0, 1),
    )
    result = calc(sim)
    assert result.source_counts == {"star": 5, "gas": 3, "dm": 7}
    assert result.ids.tolist() == [7, 8, 9, 11]
    assert result.potential.components[0]["mass"] == pytest.approx(120e9)
    with pytest.raises(ValueError, match="full mass"):
        calc.filter(FamilyFilter("star"))(sim)
    with pytest.raises(ValueError, match="full mass"):
        StellarKinematics()(sim.star)
    measured = StellarKinematics(PotentialExpansion(2.0, lmax=0, nmax=0))(sim)
    assert measured.potential.components[0]["count"] == 15
    with pytest.raises(ValueError, match="common mass"):
        StellarKinematics(PotentialExpansion().filter(FamilyFilter("star")))
    with pytest.raises(ValueError, match="full mass"):
        StellarKinematics(PotentialExpansion())(sim.star)


def test_empty_selection_invalid_fields_and_parameters():
    sim = tracers([1.0, 1.0])
    assert not len(StellarKinematics(field(), selection=[False, False])(sim).ids)
    for opts in (
        {"axis": (0, 0, 0)},
        {"min_spin": -1.0},
        {"nphi": True},
        {"aperture": 0.0},
        {"selection": [0, 1]},
        {"center": [1]},
        {"radii": []},
        {"energy_scale": -1.0},
    ):
        with pytest.raises(ValueError):
            StellarKinematics(field(), **opts)(sim)
    sim["iord"][1] = sim["iord"][0]
    with pytest.raises(ValueError, match="unique"):
        StellarKinematics(field())(sim)


def _ring_sample(inner, *, unequal=False):
    # Six coherent inner rings can be hidden by the outer stars in the global harmonic.
    n = 200
    radii = np.repeat(np.arange(32) + 0.37, n)
    sim = tracers(1.0, radii)
    phi = np.tile(2 * np.pi * np.arange(n) / n, 32)
    phi[: inner * n] = 0.2 + (np.arange(inner * n) % 2) * np.pi
    d = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
    sim["pos"][:] = radii[:, None] * d
    sim["vel"][:] = np.cross([0, 0, 1], d) * (np.sqrt(GM * radii) / (radii + 2))[:, None]
    if unequal:
        sim["mass"][::n] = 10000
    return sim


def test_shared_harmonic_preserves_modes_empty_annuli_and_angular_rates():
    from pynbodyext.kernels.bars import annular_harmonics

    z = np.array([1, -1, 2j, -2j])
    index = np.array([0, 0, 2, 2])
    r = annular_harmonics(index, np.ones(4), z, 3, (0, 2), 2, velocity=4j * z)
    np.testing.assert_array_equal(r["count"], [2, 0, 2])
    np.testing.assert_allclose(r["coefficient"][:, 1], [1, np.nan, -1], atol=1e-14)
    assert np.isnan(r["angle"][:, 0]).all() and np.isnan(r["amplitude"][1]).all()
    assert r["pattern_speed"].units == units.Unit("km s^-1 kpc^-1")
    np.testing.assert_allclose(r["pattern_speed"][:, 1], [4, np.nan, 4])
    np.testing.assert_allclose(r["inertia_pattern_speed"], [4, np.nan, 4])


@pytest.mark.parametrize("direction", [[1, -3, 2], [0, 1, 0]])
def test_radial_coherence_survives_global_dilution_and_matches_live_tilted_profiles(direction):
    from pynbodyext.calculate import Bin1D, Pipeline
    from pynbodyext.properties import FourierModes, bar_structure
    from pynbodyext.transforms import AlignVec

    sim = _ring_sample(6)
    axis, x, y = orientation_basis(direction)
    for key in ("pos", "vel"):
        sim[key][:] = np.asarray(sim[key]) @ np.array([x, y, axis])
    original = np.asarray(sim["pos"]).copy()
    f = StellarKinematics(field(), axis=axis)(sim)
    assert "strong_m2" not in f.warnings and "coherent_m2" in f.warnings
    assert f.diagnostics["a2"] == pytest.approx(6 / 32)
    assert "m2_grid_sensitive" not in f.warnings
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(f.decompose("circularity")))
    assert saved.warnings == f.warnings
    assert len(saved.features.m2_profiles) == 2
    # These coplanar orbits sit on the middle edge. Keep the measured
    # edges and share one rotation rather than rounding the half radius.
    plans = {}
    for bins, profile in zip((16, 32), saved.features.m2_profiles, strict=True):
        assert profile["resolved"] and len(profile["count"]) == bins
        edges = np.r_[0, np.asarray(profile["r_max"])]
        np.testing.assert_allclose(edges, np.linspace(0, 2 * 15.37, bins + 1))
        plans[str(bins)] = FourierModes(Bin1D("rxy", edges=edges), modes=(2,), min_particles=100, pattern_speed=False)
    result = Pipeline(plans).transform(AlignVec(axis))(sim)
    np.testing.assert_allclose(sim["pos"], original, atol=1e-12)
    for bins, profile in zip((16, 32), saved.features.m2_profiles, strict=True):
        live = result[str(bins)]
        np.testing.assert_array_equal(profile["count"], live["count"])
        np.testing.assert_allclose(profile["coefficient"], live["coefficient"], atol=1e-13)
        assert profile["coherence"]["detected"]
        np.testing.assert_array_equal(profile["coherence"]["mask"], bar_structure(live, min_bins=3)["mask"])


def test_profile_diagnostics_distinguish_grid_dependence_from_limited_mass_support():
    calc = StellarKinematics(field())
    short = calc(_ring_sample(3))
    assert {"coherent_m2", "m2_grid_sensitive"}.issubset(short.warnings)
    assert "m2_underresolved" not in short.warnings
    dominated = calc(_ring_sample(6, unequal=True))
    assert "m2_underresolved" in dominated.warnings and "coherent_m2" not in dominated.warnings
    for profile in dominated.m2_profiles:
        assert profile["count"].max() >= 100 and not profile["supported"].any()
        assert np.isnan(profile["amplitude"]).all()
    tiny = calc(tracers([1.0] * 50))
    assert tiny.m2_profiles == () and "m2_underresolved" in tiny.warnings
    assert calc(tracers([1.0, -1.0])).m2_profiles == ()


def test_alignment_is_scale_invariant_and_rejects_unstable_north_before_rotating():
    from pynbodyext.transforms import AlignVec

    sim = tracers([0.8, -0.4])
    before = np.asarray(sim["pos"]).copy()
    with pytest.raises(ValueError, match="parallel"):
        AlignVec((0, 0, 1), up=(1e-14, 0, 1))(sim)
    np.testing.assert_array_equal(sim["pos"], before)
    for scale in (1e-250, 1e250):
        handle = AlignVec((0, scale, 0), up=(scale, 0, 0))(sim)
        np.testing.assert_allclose(sim["pos"], before[:, [2, 0, 1]])
        handle.revert()
        np.testing.assert_array_equal(sim["pos"], before)
