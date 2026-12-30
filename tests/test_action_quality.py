"""Keep force-budget evidence distinct from quadrature convergence and temporal coverage."""

from copy import deepcopy

import numpy as np
import pytest
from test_adaptive_potential import scf, sphere, truth
from test_potential_quality import ring
from test_radial_migration import stars

from pynbodyext import properties as p
from pynbodyext.calculate import ValueCodec, calculator_from_signature


def fitted(*, tolerance=0.05, flatten=False):
    q, m = sphere(192)
    if flatten:
        q[:, 2] = 0
    return p.fit_adaptive_potential(
        q,
        m,
        targets={"inner": ring(0.84, -0.02), "outer": ring(1.16, 0.02)},
        goal="smooth",
        reference=truth,
        candidates=scf(0, 2, symmetry="axisymmetric") if flatten else scf(0, 0),
        limits={"force": tolerance},
    )


def replay(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


@pytest.mark.parametrize("tolerance,passed", [(0.05, True), (1e-11, False)])
def test_force_decision_point_turns_and_matching_rings_are_independent(tolerance, passed):
    field = fitted(tolerance=tolerance)
    speed = np.sqrt(-float(field.acceleration([1, 0, 0])[0]))
    x = np.tile([1.0, 0, 0], (4, 1))
    v = speed * np.array([[0, 1, 0], [0, -0.4, 0], [0, 1.4, 0], [0, np.cos(0.1), np.sin(0.1)]])
    a = replay(p.orbital_actions(dict(field), x, v))
    g = replay(p.guiding_centre(dict(field), x, v))
    assert a.potential_quality == g.potential_quality == field.quality_summary()["potential_quality"]
    assert a.potential_quality["passed"] is passed
    assert a.valid.all() and g.valid.all()
    assert a.in_sample_bounds.all() and g.in_sample_bounds.all()
    assert a.turning_in_sample_bounds.tolist() == [True, False, False, False]
    assert g.guiding_in_sample_bounds.tolist() == [True, False, False, True]
    assert g.circle_in_sample_bounds.tolist() == [True, False, False, True]
    assert g.local_circle_in_sample_bounds.all()
    assert a.jphi[1] < 0 and g.epsilon[1] < 0
    tilted = p.guiding_centre(field, x[:1], [[0, 0, speed]], axis=[0, 1, 0])
    assert tilted.valid[0] and tilted.in_sample_bounds[0]
    assert not tilted.guiding_in_sample_bounds[0] and not tilted.circle_in_sample_bounds[0]


def test_projection_keeps_original_evidence_without_certifying_a_new_field():
    field = fitted(flatten=True)
    x = [[1.0, 0, 0], [0, 0, 1.0]]
    v = [[0, 90.0, 0], [0, -90.0, 0]]
    # The original fitted envelope is thin in z, even when the projection is about x.
    a = p.orbital_actions(field, x, v, axis=[1, 0, 0], symmetrize=True)
    assert a.source_potential_quality == field.quality_summary()["potential_quality"]
    assert a.source_in_sample_bounds.tolist() == [True, False]
    assert "potential_quality" not in a and "in_sample_bounds" not in a
    projected = field.axisymmetric([1, 0, 0])
    assert "quality" not in projected
    field.components[0]["coefficients"][0, 0] *= 1.01
    with pytest.raises(ValueError, match="stale"):
        field.axisymmetric()
    with pytest.raises(ValueError, match="stale"):
        p.orbital_actions(field, x, v, symmetrize=True)
    with pytest.raises(ValueError, match="stale"):
        p.guiding_centre(field, x, v)


def test_adaptive_toy_and_track_have_separate_settings_and_coverage():
    field, toy = fitted(), fitted(tolerance=1e-11)
    phase = [[1.0, 0, 0], [1.45, 0, 0]]
    vel = [[0, 123.3, 1], [0, -120, 5]]
    t = field.integrate(phase, vel, dt=0.05, steps=128)
    fit = p.fit_orbit_actions(t, toy=toy, spectrum=True)
    assert fit.potential_quality == t.potential_quality == fit.spectrum.potential_quality
    assert fit.toy_potential_quality == toy.quality_summary()["potential_quality"]
    assert fit.toy_potential_quality["fit_settings_id"] != t.potential_quality["fit_settings_id"]
    np.testing.assert_array_equal(fit.in_sample_bounds, t.in_sample_bounds)
    np.testing.assert_array_equal(fit.toy_in_sample_bounds, t.in_sample_bounds)
    assert fit.in_sample_bounds.tolist() == [True, False]
    k = p.OrbitIntegration(phase, vel, dt=0.05, steps=128, source=p.PotentialExpansion(1, nmax=0, lmax=0))
    plan = p.FitOrbitActions(source=k, toy=toy)
    size = toy.quality["reference_values"][1].nbytes
    recipe = plan.to_signature(inline_array_bytes=size)
    assert not p.FitOrbitActions(source=k, toy=field).to_signature().same_identity(plan.to_signature())
    toy.components[0]["coefficients"][0, 0] *= 1.02
    rebuilt = calculator_from_signature(recipe)
    assert recipe.same_identity(plan.to_signature(inline_array_bytes=size))
    assert rebuilt.to_signature().same_identity(plan.to_signature())
    assert rebuilt.process(t).toy_potential_quality == fit.toy_potential_quality
    bad = deepcopy(t)
    bad["in_sample_bounds"] = np.array([True])
    with pytest.raises(ValueError, match="one sample flag"):
        p.fit_orbit_actions(bad)


def test_scan_checks_unsampled_positions_and_preserves_the_fitted_track():
    field = fitted(flatten=True)
    t = field.integrate([1, 0, 0], [0, 105, 0.6], dt=0.02, steps=128)
    assert t.in_sample_bounds.all()
    # A missing vertical excursion is enough to invalidate a *coverage* flag.
    # Index 1 is not a member of the 32 samples used for the action scan.
    t["position"][1, 0, 2] = 0.03
    t["in_sample_bounds"][0] = False
    scan = p.scan_focal_lengths(field, t, [0.5], samples=32)
    assert scan.potential_quality == scan.scan_potential_quality == t.potential_quality
    assert not scan.in_sample_bounds[0] and not scan.scan_in_sample_bounds[0]


@pytest.mark.parametrize("project", [False, True])
def test_migration_uses_the_original_chart_and_independent_reference_decisions(project):
    initial, final = fitted(), fitted(tolerance=1e-11)
    a = stars([1, 2], [1, 1.4], model=initial)
    # Relabel x and z with a proper rotation. The fitted shell retains its native z limits.
    turn = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    b = stars([2, 1], [1.4, 1], model=final, rotation=turn, axis=turn[:, 2])
    h = replay(
        p.radial_migration(
            {0: a, 1: b},
            times_gyr={0: 1, 1: 2},
            edges=[0, 2],
            orientations={0: np.eye(3), 1: turn.T},
            symmetrize=project,
        )
    )
    end = h.epochs[1]
    before = initial.quality_summary()["potential_quality"]
    after = final.quality_summary()["potential_quality"]
    prefix = "source_" if project else ""
    assert end.fixed[prefix + "potential_quality"] == before
    assert end.epoch[prefix + "potential_quality"] == after
    assert end.fixed[prefix + "in_sample_bounds"].tolist() == [False, True]
    assert end.epoch[prefix + "in_sample_bounds"].tolist() == [False, False]
    assert "quality" not in end.potential
    np.testing.assert_allclose(end.epoch.source_to_aligned[2], turn[:, 2])
    if project:
        assert "potential_quality" not in end.epoch and "potential_quality" not in end.fixed
    else:
        assert end.fixed.guiding_in_sample_bounds.tolist() == [False, True]
        assert not end.epoch.guiding_in_sample_bounds.any()
        assert not end.epoch.turning_in_sample_bounds.any()
    step = h.intervals[0]
    np.testing.assert_allclose(step.delta("guiding_radius"), 0, atol=1e-9)
    assert step.field_support().tolist() == [False, not project]
    assert step.field_support("jr", "axis_effect").tolist() == [False, not project]
    assert not step.field_support("jz", "epoch").any()
    assert not step.field_support("offset", "potential_effect").any()
    keep = step.shared_ids[step.field_support()]
    assert step.matrix(ids=keep).matched.count == int(not project)
    assert step.matrix().matched.count == 2


def test_field_support_requires_a_decision_at_both_ends_and_comparable_axes():
    initial, final = fitted(), fitted(tolerance=1e-11)
    a = stars([1], [1], model=initial)
    b = stars([1], [1], model=final)
    h = p.radial_migration({0: a, 1: b}, times_gyr={0: 1, 1: 2}, edges=[0, 2])
    step = h.intervals[0]
    assert step.field_support()[0] and step.after.epoch.in_sample_bounds[0]
    assert not step.field_support("guiding_radius", "epoch")[0]
    assert not step.field_support("jr", "potential_effect")[0]
    assert step.field_support("jz", "axis_effect")[0]
    with pytest.raises(ValueError, match="coordinate"):
        step.field_support("lz")
    with pytest.raises(ValueError, match="reference"):
        step.field_support("jr", "typo")
    bare = stars([1], [1])
    h = p.radial_migration({0: bare, 1: bare}, times_gyr={0: 1, 1: 2}, edges=[0, 2])
    assert not h.intervals[0].field_support().any()
    flip = stars([1], [1], model=initial, axis=[0, 0, -1])
    h = p.radial_migration({0: a, 1: flip}, times_gyr={0: 1, 1: 2}, edges=[0, 2])
    step = h.intervals[0]
    assert step.field_support()[0] and not step.field_support("jr", "epoch")[0]


@pytest.mark.parametrize("method", ["staeckel", "adiabatic", "cylindrical"])
def test_excursion_with_a_declared_plane_uses_native_height_limits(method):
    m = fitted()
    speed = np.sqrt(-float(m.acceleration([1, 0, 0])[0]))
    options = {"method": method}
    if method == "staeckel":
        options["focal_length"] = 0.5
    result = p.orbital_actions(m, [1, 0, 0], [0, 0, speed], axis=[0, 1, 0], **options)
    assert result.valid[0] and result.in_sample_bounds[0]
    assert result.vertical_limit[0] == 0
    assert not result.turning_in_sample_bounds[0]


@pytest.mark.parametrize("method", ["staeckel", "adiabatic"])
def test_confocal_and_vertical_extrema_are_physical_lengths(method):
    field = fitted(flatten=True)
    speed = np.sqrt(-float(field.acceleration([1, 0, 0])[0]))
    x = np.tile([1.0, 0, 0], (4, 1))
    v = [[0, speed, 0], [0, -speed, 1], [0, speed, 4.5], [40, speed, 1]]
    a = p.orbital_actions(field, x, v, method=method)
    assert a.valid.all() and a.in_sample_bounds.all()
    assert a.turning_in_sample_bounds.tolist() == [True, True, False, False]
    if method == "staeckel":
        # Latitude in radians may be smaller than the numerical kpc threshold.
        assert a.vertical_limit[2] < 0.02
        assert (
            np.hypot(a.radial_bounds[2, 1].item(), a.focal_length[2].item()) * np.sin(a.vertical_limit[2].item()) > 0.02
        )


@pytest.mark.parametrize("basis", ["plummer", "hernquist"])
def test_even_zonal_fit_precedes_selection_and_preserves_the_old_axial_choice(basis, tmp_path):
    x, m = sphere(257)
    x[:, 2] = x[:, 2] * 0.35 + 0.19
    settings = scf(3, 5, basis=basis)
    axial = p.fit_potential(x, m, **settings, symmetry="axisymmetric")
    assert axial.components[0]["coefficients"][:, 1].any()
    with pytest.raises(ValueError, match="asymmetric_height"):
        p.orbital_actions(axial, [1, 0, 0], [0, 110, 2])
    settings["symmetry"] = "axisymmetric_even"
    even = p.fit_potential(x, m, **settings)
    test = ring(1.04, 0.16)
    np.testing.assert_allclose(even.potential(test), even.potential(test * [1, 1, -1]))
    np.testing.assert_allclose(even.acceleration(test), axial.axisymmetric().acceleration(test), rtol=1e-12)
    kwargs = {
        "targets": ring(0.94, -0.21),
        "validation": test,
        "goal": "smooth",
        "reference": even.evaluate,
        "candidates": settings,
        "limits": {"force": 1e-9},
        "max_terms": 12,
    }
    fit = p.fit_adaptive_potential(x, m, **kwargs)
    assert fit.quality["passed"]
    assert fit.quality["validation"]["passed"]
    np.testing.assert_allclose(
        fit.components[0]["coefficients"], even.components[0]["coefficients"], atol=1e-6, rtol=1e-12
    )
    inactive = np.ones(36, bool)
    inactive[[0, 4, 16]] = False
    stats = next(iter(fit.quality["source"].values()))["statistics"]
    for name in ("raw", "gain", "variance", "cross"):
        assert not stats[name][:, inactive].any()
    fit.save(tmp_path / "even.npz")
    restored = p.PotentialModel.load(tmp_path / "even.npz")
    assert restored.quality_summary() == fit.quality_summary()
    a = p.orbital_actions(restored, [1, 0, 0], [2, 100, 1], focal_length=0.7)
    assert a.potential_quality["passed"]
    recipe = p.PotentialExpansion(**settings)
    assert calculator_from_signature(recipe.to_signature()).symmetry == "axisymmetric_even"
    with pytest.raises(ValueError, match="(candidate|terms|budget)"):
        p.fit_adaptive_potential(x, m, **(kwargs | {"max_terms": 11}))
