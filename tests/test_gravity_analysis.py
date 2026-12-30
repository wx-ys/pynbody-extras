"""Numerical settings, gauge and membership in particle analysis callers."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

require_native()

from pynbodyext.analysis import schwarzschild as sc
from pynbodyext.calculate import Bin1D, CalculatorBase, ValueCodec
from pynbodyext.gravity import Gravity, KernelKind, MeshRefinement, prepare_gravity
from pynbodyext.properties import (
    CylindricalExpansion,
    GravitationalTorque,
    IterativeUnbinding,
    PotentialModel,
    RotationCurve,
    SelfBinding,
    TorqueMatrix,
    direct_field,
    integrate_orbit,
    particle_field,
)


def _snapshot(n=190):
    rng = np.random.default_rng(3461)
    s = pynbody.new(dm=n)
    s["pos"] = SimArray(rng.uniform(-4.95, 4.95, (n, 3)), "kpc")
    s["vel"] = SimArray(rng.normal(0, 0.1, (n, 3)), "km s^-1")
    s["mass"] = SimArray(rng.uniform(1e5, 1e7, n), "Msol")
    return s


def _replay(node):
    rebuilt = CalculatorBase.from_key(node.signature_key)
    assert rebuilt.signature_key == node.signature_key
    return rebuilt


@pytest.mark.parametrize("method", ["ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"])
def test_torque_reports_the_correct_periodic_reference_and_chart(method):
    s = _snapshot(53)
    mesh = method in ("pm", "p3m", "treepm", "fmmpm")
    options = {
        "method": method,
        "threads": 2,
        "box_size": "10000 pc",
        "check": 5,
        "kernel": "spline",
        "softening": "140 pc" if method != "pm" else 0.0,
        "theta": 0.0,
    }
    if mesh:
        options.update(mesh=36, assignment="pcs", interlace=True)
    node = GravitationalTorque(["dm"], **options)
    result = _replay(node)(s)
    assert result.boundary == "periodic"
    assert not result.compact and result.check_method == "ewald"
    assert result.solver_info["dm"]["method"] == method
    coords = np.asarray(s["pos"])
    g = Gravity(coords, s["mass"], 0.14 if method != "pm" else 0.0, KernelKind.Spline)
    ref = g.solve(method="ewald", box_size=10.0, tolerance=1e-14)
    factor = units.G.in_units("kpc km^2 s^-2 Msol^-1")
    reference = factor * ref.acceleration
    error = np.asarray(result.acceleration[0]) - reference
    i = result.check_indices
    np.testing.assert_allclose(result.errors["dm"].acceleration.absolute, np.linalg.norm(error[i], axis=1), atol=2e-11)
    if method != "pm":
        assert np.linalg.norm(error) / np.linalg.norm(reference) < (0.002 if mesh else 1e-11)
    np.testing.assert_allclose(result.specific[0], np.cross(coords, result.acceleration[0]), atol=3e-12)
    matrix = _replay(TorqueMatrix(["dm"], **options))(s)
    assert not matrix.conservation_expected
    np.testing.assert_allclose(matrix.torque[0, 0], result.total[0], rtol=2e-12, atol=1e-5)


def test_compact_selection_still_receives_the_requested_images():
    s = _snapshot(2)
    s["pos"][:] = [[1.0, 0.0, 0.0], [-2.9, 0.4, 0.0]]
    periodic = GravitationalTorque(method="ewald", box_size=10.0)(s)
    nearest = GravitationalTorque(method="direct", box_size=10.0)(s)
    assert periodic.compact and periodic.boundary == "periodic"
    assert nearest.boundary == "nearest_image"
    assert periodic.acceleration.units == nearest.acceleration.units == units.Unit("km^2 s^-2 kpc^-1")
    delta = np.asarray(periodic.acceleration) - np.asarray(nearest.acceleration)
    assert np.linalg.norm(delta) > 0.1 * np.linalg.norm(np.asarray(nearest.acceleration))
    with pytest.raises(ValueError, match="box_size"):
        GravitationalTorque(method="treepm")
    with pytest.raises(ValueError, match="split_scale"):
        GravitationalTorque(method="tree", split_scale=1.0)
    a = GravitationalTorque(method="treepm", box_size=10, mesh=48)
    b = GravitationalTorque(method="treepm", box_size=10, mesh=64)
    assert a.signature_key != b.signature_key


def test_self_torque_and_isolated_energy_replay_the_selected_fmm():
    s = _snapshot(321)
    options = {"method": "fmm", "multipole_order": 5, "theta": 0.3, "softening": "120 pc", "threads": 1}
    torque = _replay(GravitationalTorque(**options))(s)
    assert torque.solver_info["dm"]["symmetric_walk"]
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(torque))
    assert saved.solver_info["dm"]["multipole_order"] == 5
    f = _replay(SelfBinding(**options))
    direct = SelfBinding(method="direct", softening="120 pc")
    assert f.signature_key != direct.signature_key
    np.testing.assert_allclose(f(s)["potential"], direct(s)["potential"], rtol=3e-5)
    bound = _replay(IterativeUnbinding(**options))(s)
    np.testing.assert_array_equal(bound["bound"], True)
    with pytest.raises(ValueError, match="method"):
        SelfBinding(method="ewald")
    with pytest.raises(ValueError, match="multipole_order"):
        IterativeUnbinding(method="fmm", multipole_order=1)


def test_radial_query_and_rotation_recipe_use_identical_particle_options():
    s = _snapshot()
    s["pos"][:] *= 0.05
    rings = Bin1D("rxy", edges=[1, 2, 3, 4])
    kwargs = {
        "method": "midplane",
        "softening": "100 pc",
        "solver": "fmm",
        "theta": 0.35,
        "multipole_order": 5,
        "threads": 1,
    }
    calc = _replay(RotationCurve(rings, **kwargs))
    direct = RotationCurve(rings, method="midplane", softening=0.1)
    assert calc.signature_key != direct.signature_key
    key = rings.queries.rotation_curve(**kwargs).v_circ
    assert key != rings.queries.rotation_curve(method="midplane", softening=0.1).v_circ
    measured = calc(s)["v_circ"]
    np.testing.assert_allclose(measured, _replay(rings[key])(s))
    np.testing.assert_allclose(measured, direct(s)["v_circ"], rtol=1e-4)
    with pytest.raises(ValueError, match="midplane"):
        RotationCurve(rings, solver="fmm")
    with pytest.raises(ValueError, match="method"):
        rings.queries.rotation_curve(method="midplane", solver="ewald")


def test_prepared_particle_fields_survive_source_edits_and_integrate_orbits():
    s = _snapshot(1)
    s["pos"][:] = 0
    s["mass"][:] = 1e10
    exact = direct_field(s, softening="500 pc")
    orbit = particle_field(s, method="fmm", softening="500 pc", atol=SimArray(1e-10, "km^2 s^-2 kpc^-1"))
    periodic = particle_field(
        s,
        method="treepm",
        kernel="spline",
        softening=0.5,
        box_size="20000 pc",
        split_scale="600 pc",
        mesh=40,
        threads=1,
    )
    s["pos"][0, 0] = -1
    s["mass"][:] *= 3
    q = SimArray([2.0, 0, 0], "kpc")
    for left, right in zip(exact(q), orbit(q), strict=True):
        assert left.units == right.units
        np.testing.assert_allclose(left, right)
    for left, right in zip(periodic(q), periodic([22, 0, 0]), strict=True):
        np.testing.assert_allclose(left, right, atol=5e-10)
    v = [0, np.sqrt(-2 * float(exact(q)[1][0])), 0]
    track = integrate_orbit(orbit, q, v, steps=32, dt=0.1, method="yoshida4")
    np.testing.assert_allclose(np.linalg.norm(track.position, axis=2), 2, rtol=1e-8)


def test_cylindrical_sampling_metadata_and_old_archives(tmp_path):
    s = _snapshot(32)
    kwargs = {"radii": [0, 1, 2, 3], "heights": [-1, 0, 0.5, 1], "softening": 0.2, "mmax": 2, "nphi": 8, "threads": 1}
    node = _replay(CylindricalExpansion(**kwargs, method="fmm", theta=0.0, multipole_order=5))
    default = CylindricalExpansion(**kwargs)
    assert node.signature_key != default.signature_key
    model = node(s)
    path = tmp_path / "sample.npz"
    model.save(path)
    saved = PotentialModel.load(path)
    assert saved.components[0]["method"] == "fmm" and saved.components[0]["multipole_order"] == 5
    q = [[1, 0, 0], [2, 0, 0.5]]
    np.testing.assert_allclose(saved.potential(q), default(s).potential(q), rtol=2e-13)
    with np.load(path, allow_pickle=False) as data:
        fields = {k: v for k, v in data.items() if k not in ("c0_method", "c0_multipole_order")}
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, **fields)
    np.testing.assert_array_equal(PotentialModel.load(legacy).potential(q), saved.potential(q))
    with pytest.raises(ValueError, match="method"):
        CylindricalExpansion(**kwargs, method="pm")


def test_refinement_geometry_has_the_same_physical_frame_as_the_orbit_and_snapshot():
    s = _snapshot(64)
    s["pos"][:] = 1 + np.asarray(s["pos"]) / 10
    q = SimArray([[1250.0, 1200.0, 1540.0], [2160.0, 1650.0, 500.0]], "pc")
    raw = MeshRefinement([1.0, 1.0, 1.0], width=4.0, mesh=40)
    converted = MeshRefinement(SimArray([1000.0, 1000.0, 1000.0], "pc"), width=SimArray(4000.0, "pc"), mesh=40)
    opts = {"method": "p3m", "box_size": "10000 pc", "softening": "50 pc", "mesh": 32, "threads": 1}
    expected = particle_field(s, refinement=raw, **opts)(q)
    actual = particle_field(s, refinement=converted, **opts)(q)
    for ref, value in zip(expected, actual, strict=True):
        np.testing.assert_allclose(ref, value, rtol=2.0e-13)
    snapshot = prepare_gravity(s, refinement=converted, kernel=KernelKind.Plummer, **opts).evaluate(q)
    np.testing.assert_allclose(np.asarray(snapshot.potential), np.asarray(expected[0]), rtol=2.0e-12)
    physical_acceleration = expected[1].in_units(snapshot.acceleration.units)
    np.testing.assert_allclose(np.asarray(snapshot.acceleration), np.asarray(physical_acceleration), rtol=2.0e-12)
    assert snapshot.diagnostics["refinement_centre"] == (1.0, 1.0, 1.0)
    assert snapshot.diagnostics["refinement_width"] == 4.0


def test_string_lengths_convert_to_comoving_native_positions():
    s = _snapshot(10)
    s["pos"].units = "kpc a h^-1"
    s.properties.update(a=0.5, h=0.25)
    opts = {"kernel": KernelKind.Plummer, "method": "ewald", "threads": 1}
    q = SimArray([[1700.0, 10.0, 0.0]], "pc")
    r = prepare_gravity(s, softening="500 pc", box_size="20 kpc", split_scale="1.5 kpc", **opts).evaluate(q)
    ref = prepare_gravity(s, softening=0.25, box_size=10.0, split_scale=0.75, **opts).evaluate(q)
    np.testing.assert_allclose(r.acceleration, ref.acceleration, rtol=5e-13)
    np.testing.assert_allclose(r.potential, ref.potential, rtol=5e-13)


def test_orbit_library_checks_the_source_even_at_a_degenerate_launch():
    x, m = np.zeros((1, 3)), np.array([1e9])
    # Use the actual conversion. Rounding to decimal 0.2 can differ by an ulp.
    h = float(units.Unit("200 pc").in_units("kpc"))
    left = direct_field(x, m, softening=h, threads=1)
    right = particle_field([[2, 0, 0]], m, method="direct", softening=h)
    probe = [1, 0, 0]
    # A check on the launch energy alone cannot distinguish these fields.
    np.testing.assert_array_equal(left(probe)[0], right(probe)[0])
    np.testing.assert_array_equal(left(probe)[1], -right(probe)[1])
    x[:] = np.nan
    m[:] = 0
    other = particle_field(SimArray([[0, 0, 0]], "pc"), [1e9], method="direct", softening="200 pc", threads=2)
    opts = {"dt": 0.1, "steps": 32}
    for label in (None, "run-A"):
        s = sc.start_space(left, probe, -2000, direction=[0, 1, 0], field_id=label)
        ref = sc.build_library(left, s, field_id=label, **opts)
        assert ref.field_id == s.settings["field"] and ref.valid[0]
        assert ref.signature == sc.build_library(other, s, field_id=label, **opts).signature
        with pytest.raises(ValueError, match="same potential"):
            sc.build_library(right, s, field_id=label, **opts)
        with pytest.raises(ValueError, match="same potential"):
            sc.build_library(left, s, field_id="run-B", **opts)


def test_orbit_library_keys_include_physical_law_and_numerical_choices():
    x = [[0.0, 0.0, 0.0], [0.15, 0.1, 0.1]]
    m = [1e9, 1e8]

    def label(mass=m, softening=0.02, kernel="spline", method="fmm", **opts):
        field = particle_field(x, mass, method=method, softening=softening, kernel=kernel, **opts)
        return sc.start_space(field, [1, 0, 0], 5000).settings["field"]

    base = label()
    assert base == label(softening=[0.02, 0.02])
    labels = [
        base,
        label(mass=m[::-1]),
        label(kernel="plummer"),
        label(softening=[0.02, 0.01]),
        label(softening=np.nextafter(0.02, 1.0)),
        label(block_size=1),
        label(multipole_order=5, theta=0.3),
        label(method="direct"),
        label(method="ewald", box_size=8),
        label(method="p3m", box_size=8, mesh=40),
        label(method="p3m", box_size=8, mesh=48),
    ]
    assert len(set(labels)) == len(labels)


def test_orbit_library_replays_fixed_receiver_geometry_across_tracer_batches():
    rng = np.random.default_rng(233)
    x = rng.normal(size=(333, 3)) * 0.25
    m = rng.uniform(1e6, 1e7, len(x))
    q = rng.normal(size=(8, 3))
    q[:, 0] += 3.0
    f = particle_field(x, m, method="fmm", softening=0.2, block_size=1, threads=1, multipole_order=5)
    s = sc.start_space(f, q, 1000, direction=[0, 1, 0])
    controls = {"dt": 0.05, "steps": 16, "max_drift": None}
    serial = sc.build_library(f, s, batch_size=1, **controls)
    multi = sc.build_library(f, s, batch_size=4, workers=2, **controls)
    assert serial.valid.all() and multi.valid.all()
    assert serial.field_id == multi.field_id
    left, right = serial.replay(), multi.replay()
    for key in ("position", "velocity"):
        np.testing.assert_allclose(left[key], right[key], rtol=3e-14, atol=2e-14)


@pytest.mark.parametrize("method", ["direct", "ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"])
def test_a_torque_origin_change_preserves_the_periodic_field(method):
    s = _snapshot(61)
    options = {"method": method, "box_size": 10.0, "threads": 1, "check": 4}
    if method in {"pm", "p3m", "treepm", "fmmpm"}:
        options.update(mesh=36, assignment="pcs")
    first = GravitationalTorque(["dm"], **options)(s)
    centre = np.array([2.37, 1.85, -3.1])
    second = GravitationalTorque(["dm"], center=centre, **options)(s)
    np.testing.assert_array_equal(first.acceleration, second.acceleration)
    np.testing.assert_array_equal(first.errors["dm"].acceleration.absolute, second.errors["dm"].acceleration.absolute)
    assert second.solver_info["dm"]["boundary"] == second.boundary
    levers = np.asarray(s["pos"]) - centre
    levers -= 10 * np.rint(levers / 10)
    np.testing.assert_allclose(second.specific[0], np.cross(levers, first.acceleration[0]), atol=3e-12)


@pytest.mark.parametrize(
    "method", ["direct", "tree", "fmm", "ewald", "tree_ewald", "fmm_ewald", "p3m", "treepm", "fmmpm"]
)
def test_torque_origin_cannot_merge_distinct_very_close_particles(method):
    s = _snapshot(2)
    h = 2.0e-17
    s["pos"][:] = [[h, 0, 0], [1.0, 0, 0]]
    options = {"method": method, "box_size": 1.0, "threads": 1, "center": [0.2, 0.3, 0.0]}
    result = GravitationalTorque(**options)(s)
    assert result.compact
    g = units.G.in_units("kpc km^2 s^-2 Msol^-1")
    forces = g * np.asarray(s["mass"])[::-1] * np.array([-1, 1]) / h**2
    np.testing.assert_allclose(result.acceleration[0, :, 0], forces, rtol=3e-14)
    np.testing.assert_allclose(result.specific[0, :, 2], 0.3 * forces, rtol=3e-14)


@pytest.mark.parametrize("theta, method", [(0.0, "direct"), (0.375, "tree")])
def test_implicit_disk_sampler_keeps_legacy_recipe_and_output(theta, method):
    args = [[0, 1, 2, 3], [-2, -1, 1, 2], 1]
    before = (
        'pe1:{"@properties.CylindricalExpansion":{"heights":{"items":[-2,-1,1,2],"type":"tuple"},'
        '"radii":{"items":[0,1,2,3],"type":"tuple"},"softening":1' + (',"theta":0.375' if theta else "") + "}}"
    )
    old = CalculatorBase.from_key(before)
    now = CylindricalExpansion(*args, theta=theta)
    assert old.signature_key == now.signature_key == before
    assert old.theta == now.theta == theta
    explicit = _replay(CylindricalExpansion(*args, theta=theta, method=method))
    other_order = _replay(CylindricalExpansion(*args, theta=theta, multipole_order=5))
    assert len({now.signature_key, explicit.signature_key, other_order.signature_key}) == 3
    s = _snapshot(39)
    a = old(s).components[0]
    b = explicit(s).components[0]
    assert set(b) - set(a) == {"method", "multipole_order"}
    assert b["method"] == method and b["multipole_order"] == 3
    assert other_order(s).components[0]["multipole_order"] == 5
    np.testing.assert_array_equal(a["coefficients"], b["coefficients"])


def test_disk_tree_and_fmm_zero_angle_survives_recipe_defaults():
    for method in ("tree", "fmm"):
        args = [[0, 1, 2, 3], [-2, -1, 1, 2], 1]
        default = _replay(CylindricalExpansion(*args, method=method))
        opened = _replay(CylindricalExpansion(*args, method=method, theta=0))
        assert default.theta == 0.5 and opened.theta == 0
        assert default.signature_key != opened.signature_key


@pytest.mark.parametrize("theta, order", [(0.0, 3), (0.4, 3), (0.4, 5)])
def test_adaptive_reference_shares_one_walk_per_source_partition(monkeypatch, theta, order):
    from pynbodyext.analysis._potential_sources import Partition, _sample_field
    from pynbodyext.kernels.orbit_units import GRAVITY

    rng = np.random.default_rng(2801)
    points = rng.normal(size=(37, 3))
    parts = {}
    expected_phi = np.zeros(len(points))
    expected_acc = np.zeros_like(points)
    for kernel in ("spline", "plummer"):
        parts[kernel] = Partition(
            rng.normal(size=(850, 3)), rng.random(850), rng.uniform(0.002, 0.05, 850), kernel, None, {}
        )
        g = parts[kernel].solver_for(order)
        if theta:
            expected_phi += g.tree_potentials(points, theta=theta, threads=2)
            expected_acc += g.tree_accelerations(points, theta=theta, threads=2)
        else:
            expected_phi += g.direct_potentials(points, threads=2)
            expected_acc += g.direct_accelerations(points, threads=2)

    calls = []
    solve = Gravity.solve

    def counted(self, x, **options):
        calls.append((self, options["method"]))
        return solve(self, x, **options)

    monkeypatch.setattr(Gravity, "solve", counted)
    phi, acceleration = _sample_field(parts, points, theta, order, 2)
    assert calls == [(p.solver, "tree" if theta else "direct") for p in parts.values()]
    np.testing.assert_array_equal(phi, expected_phi * GRAVITY)
    np.testing.assert_array_equal(acceleration, expected_acc * GRAVITY)


def test_example_checks_both_particle_references_and_the_mesh_mode():
    from examples.gravity_solvers import run

    errors = run(threads=2)
    assert set(errors) == {"tree", "fmm", "tree_ewald", "fmm_ewald", "p3m", "treepm", "fmmpm"}
    # The ratio here uses the norm over the entire seeded probe batch.
    assert all(0 <= ratio < 5e-4 for ratio in errors.values())
