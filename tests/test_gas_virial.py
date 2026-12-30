"""Fixed-volume tensor virial controls for surface, thermal and magnetic terms."""

import json

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.kernels.gas import GAUSS
from pynbodyext.kernels.orbit_units import ACCELERATION, KPC_PER_MYR, SPEED
from pynbodyext.kernels.virial import ENERGY, PRESSURE, RATE
from pynbodyext.properties import (
    GasVirial,
    IsoSurface,
    ParticleDeposit,
    VirialSurface,
    eulerian_history,
    eulerian_virial,
    tensor_virial,
    triangular_surface,
    virial_surface,
)

XYZ = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
C = XYZ.mean(axis=0)
VELOCITY = np.array([3.0, -4.0, 2.0])
ACC = np.array([-1.0, 2.0, 0.5])
B = np.array([1.0, -2.0, 3.0]) * 1e-10
T = np.array([0.0, 0.13, 0.27, 0.44, 0.58, 0.83, 1.0])
TIMES = dict(enumerate(T / (1000 * KPC_PER_MYR)))
DENSITY = "Msol kpc^-3"


def mesh():
    return triangular_surface(XYZ, FACES)


def base(v=VELOCITY, a=ACC, **kwargs):
    return tensor_virial([C], [v], [2.0], [a], frame="inertial", **kwargs)


def surface(v=VELOCITY, geometry=None, center=(0, 0, 0), *, magnetic=True):
    return virial_surface(
        geometry or mesh(),
        SimArray(v, SPEED),
        SimArray(2.0, DENSITY),
        pressure=SimArray(4.0, PRESSURE),
        magnetic_field=SimArray(B, GAUSS) if magnetic else None,
        center=center,
    )


def budget(t, *, geometry=None, magnetic=True, **kwargs):
    velocity = VELOCITY + ACC * t
    return eulerian_virial(
        base(velocity),
        boundary=surface(velocity, geometry, magnetic=magnetic),
        volume=SimArray([1.0], "kpc^3"),
        pressure=SimArray([4.0], PRESSURE),
        magnetic_field=SimArray([B], GAUSS) if magnetic else None,
        no_feedback=True,
        gravity_only=True,
        magnetized=magnetic,
        mass_conserved=True,
        **kwargs,
    )


def test_uniform_stream_and_stresses_cancel_in_all_components():
    result = budget(0)
    assert result.volume_ratio == pytest.approx(1)
    assert set(result.missing) == {"flux_derivative"}
    assert result.boundary.closed and result.boundary.outward
    assert all(x["coverage"] == 1 for x in result.boundary.coverage.values())
    np.testing.assert_allclose(result.I_dot.in_units(RATE), 0, atol=2e-14)
    terms = result.terms
    np.testing.assert_allclose(terms.pressure_volume, 4 * np.eye(3))
    factor = units.Unit("g cm^-1 s^-2").ratio(PRESSURE) / (4 * np.pi)
    stress = (np.dot(B, B) * np.eye(3) / 2 - np.outer(B, B)) * factor
    np.testing.assert_allclose(terms.magnetic_volume, stress)
    assert np.linalg.det(stress) < 0
    for a, b in [
        ("kinetic", "advection"),
        ("pressure_surface", "pressure_volume"),
        ("magnetic_surface", "magnetic_volume"),
    ]:
        np.testing.assert_allclose(terms[a] + terms[b], 0, atol=1e-12)
    np.testing.assert_allclose(result.partial_rhs, terms.gravity, atol=1e-12)


@pytest.mark.parametrize("magnetic", [True, False])
def test_manufactured_accelerating_stream_needs_half_flux_derivative(magnetic):
    # Uniform density, uniform v(t) and uniform body acceleration through a
    # fixed off-centre volume give constant I despite nonzero force moment.
    rows = {i: budget(t, magnetic=magnetic) for i, t in enumerate(T)}
    history = eulerian_history(rows, TIMES)
    np.testing.assert_array_equal(history.flux_stencil_size, [0, 3, 5, 5, 5, 3, 0])
    assert history.valid[1:-1].all() and not history.valid[[0, -1]].any()
    np.testing.assert_allclose(history.I_ddot[1:-1], 0, atol=3e-13)
    np.testing.assert_allclose(history.residual[1:-1].in_units(ENERGY), 0, atol=3e-12)
    expected = -(np.outer(C, ACC) + np.outer(ACC, C))
    np.testing.assert_allclose(history.flux_term[3], expected, atol=2e-13)
    np.testing.assert_allclose(history.flux_term_error[3], 0, atol=2e-13)
    assert np.isnan(history.flux_term_error[1]).all()
    assert not history.missing[3] and "flux_derivative" in history.missing[0]
    assert np.isnan(history.rhs[0]).all() and np.isfinite(history.partial_rhs[0]).all()


def test_magnetic_cancellation_with_large_energy_scale():
    field = B * 1e4
    boundary = virial_surface(mesh(), magnetic_field=SimArray(field, GAUSS))
    r = eulerian_virial(
        base(),
        gravity_only=True,
        boundary=boundary,
        volume=SimArray([1.0], "kpc^3"),
        magnetic_field=SimArray([field], GAUSS),
    )
    stress = np.asarray(r.terms.magnetic_volume.in_units(ENERGY))
    assert np.linalg.norm(stress) > 1e9
    error = np.linalg.norm(stress + np.asarray(r.terms.magnetic_surface.in_units(ENERGY)))
    assert error / np.linalg.norm(stress) < 2e-15


def test_vertex_moments_for_constant_flow_on_one_triangle():
    # x >= 0, y >= 0, x/2 + y <= 1 at z = 0, area = 1.
    triangle = triangular_surface(XYZ, [[0, 1, 2]])
    v = SimArray([1, 2, 3], SPEED)
    row = virial_surface(triangle, v, SimArray(2.0, DENSITY))
    expected = 6 * np.array([[2 / 3, 1 / 6, 0], [1 / 6, 1 / 6, 0], [0, 0, 0]])
    np.testing.assert_allclose(row.inertia_flux.in_units(RATE), expected)


def refined_surfaces():
    xyz = XYZ.tolist()
    faces = FACES.tolist()
    midpoints = {}

    def midpoint(a, b):
        edge = tuple(sorted((a, b)))
        if edge not in midpoints:
            midpoints[edge] = len(xyz)
            xyz.append((np.asarray(xyz[a]) + xyz[b]) * 0.5)
        return midpoints[edge]

    for _ in range(4):
        yield triangular_surface(xyz, faces)
        new = []
        for i, j, k in faces:
            a, b, c = midpoint(i, j), midpoint(j, k), midpoint(k, i)
            new.extend(((i, a, c), (a, j, b), (c, b, k), (a, b, c)))
        faces = new


def test_linear_pressure_gradient_force_and_spatial_convergence():
    # Centroid quadrature integrates linear traction but the product r P
    # is quadratic. Midpoint subdivision quarters its error on every face.
    gradient = np.array([1.0, 2.0, -1.0])
    exact = -0.5 * (np.outer(C, gradient) + np.outer(gradient, C))
    integral = 4 + C @ gradient
    errors = []
    for geometry in refined_surfaces():
        p = 4 + np.asarray(geometry["centroids"]) @ gradient
        row = virial_surface(geometry, pressure=SimArray(p, PRESSURE))
        assert row.closed and row.outward
        signed = np.asarray(row.terms.pressure_surface) + np.eye(3) * integral
        errors.append(np.linalg.norm(signed - exact))
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4, atol=1e-11)
    assert errors[-1] < 0.02 * np.linalg.norm(exact)


def test_nonuniform_maxwell_stress_recovers_the_lorentz_force_moment():
    # In kpc, B = b(1, x, 0) is divergence-free. Curl B cross B is
    # b²(-x, 1, 0). Integrate its moment analytically on a unit tetrahedron.
    b = 1e-10
    factor = b**2 * units.Unit("g cm^-1 s^-2").ratio(PRESSURE) / (4 * np.pi)
    second = np.outer(C, C) + (XYZ - C).T @ (XYZ - C) / 20
    force = np.column_stack((-second[:, 0], C, np.zeros(3)))
    expected = 0.5 * (force + force.T) * factor

    def field(x):
        return SimArray(b * np.column_stack((np.ones(len(x)), x[:, 0], np.zeros(len(x)))), GAUSS)

    x = C + (XYZ - C) / np.sqrt(5)
    weights = np.full(4, 0.25)
    g = tensor_virial(x, np.zeros_like(x), weights, np.zeros_like(x), frame="inertial")
    errors = []
    for wall in refined_surfaces():
        boundary = virial_surface(wall, magnetic_field=field(np.asarray(wall["centroids"])))
        result = eulerian_virial(
            g, gravity_only=True, volume=SimArray(weights, "kpc^3"), magnetic_field=field(x), boundary=boundary
        )
        measured = np.asarray(result.terms.magnetic_volume) + np.asarray(result.terms.magnetic_surface)
        errors.append(np.linalg.norm(measured - expected) / np.linalg.norm(expected))
    assert errors[-1] < 0.01
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.1)


def test_free_expansion_in_a_fixed_volume_with_changing_mass():
    # v = x / (5 + t) gives zero material acceleration and rho proportional
    # to (5 + t)^-3. The mass change is entirely due to boundary flow.
    # Equal weights at these four points integrate quadratics exactly.
    x = C + (XYZ - C) / np.sqrt(5)
    times = np.arange(5) * 0.01
    clock = dict(enumerate(times / (1000 * KPC_PER_MYR)))
    errors = []
    for wall in refined_surfaces():
        rows = {}
        for i, t in enumerate(times):
            rate = 1 / (5 + t)
            rho = (5 * rate) ** 3
            g = tensor_virial(x, x * rate, np.full(4, rho / 4), np.zeros_like(x), frame="inertial")
            face = virial_surface(
                wall,
                SimArray(np.asarray(wall["centroids"]) * rate, SPEED),
                SimArray(rho, DENSITY),
                pressure=SimArray(0.0, PRESSURE),
            )
            rows[i] = eulerian_virial(
                g,
                volume=SimArray(np.full(4, 0.25), "kpc^3"),
                boundary=face,
                integrated_pressure=SimArray(0.0, ENERGY),
                gravity_only=True,
                magnetized=False,
                mass_conserved=True,
                no_feedback=True,
            )
        h = eulerian_history(rows, clock)
        rate = 1 / (5 + times[2])
        inertia = np.asarray(h.I[2])
        assert h.valid[2]
        np.testing.assert_allclose(h.inertia_flux[2], 5 * rate * inertia, rtol=2e-14)
        np.testing.assert_allclose(h.I_dot[2], -3 * rate * inertia, rtol=2e-14)
        np.testing.assert_allclose(h.lhs[2], 6 * rate**2 * inertia, rtol=1e-8)
        np.testing.assert_allclose(h.flux_term[2], 10 * rate**2 * inertia, rtol=1e-8)
        errors.append(np.linalg.norm(np.asarray(h.residual[2])))
        assert np.all(np.diff(np.asarray(h.mass)) < 0) and np.all(h.count == 4)
        np.testing.assert_allclose(h.boundary_coverage.advection, 1)
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4, rtol=1e-5)


def test_partial_area_and_open_boundary_never_close_or_renormalize():
    rho = SimArray([2.0, 2.0, np.nan, 2.0], DENSITY)
    p = SimArray([np.nan, 4.0, np.nan, np.nan], PRESSURE)
    v = SimArray(VELOCITY, SPEED)
    partial = virial_surface(mesh(), v, rho, pressure=p)
    assert 0 < partial.coverage.advection["coverage"] < 1
    one = virial_surface(triangular_surface(XYZ, FACES[[1]]), pressure=SimArray(4.0, PRESSURE))
    np.testing.assert_allclose(partial.terms.pressure_surface, one.terms.pressure_surface)
    assert not one.closed and "boundary" in one.missing
    middle = eulerian_virial(base(), gravity_only=True, boundary=partial)
    assert middle.inertia_flux is None and np.isnan(middle.I_dot).all()
    assert {
        "advection",
        "pressure_surface",
        "magnetic_volume",
        "magnetic_surface",
        "pressure_volume",
        "feedback",
        "mass_sources",
        "inertia_flux",
    } <= set(middle.missing)
    rows = {i: budget(t) for i, t in enumerate(T)}
    rows[3] = middle
    hist = eulerian_history(rows, TIMES)
    assert not hist.valid[2:5].any() and np.isnan(hist.residual[2:5]).all()
    assert hist.derivative_valid[3]
    assert hist.boundary_coverage.advection[3] == partial.coverage.advection["coverage"]
    assert np.isnan(hist.boundary_coverage.magnetic_surface[3])
    rows[3] = None
    hist = eulerian_history(rows, TIMES)
    assert not hist.derivative_valid[2:5].any()
    assert hist.missing[3]["measurement"] == "missing"
    assert np.isnan(hist.mass[3]) and hist.count[3] == -1
    assert np.isnan(hist.boundary_coverage.pressure_surface[3])


def test_fixed_observer_mesh_units_and_independent_force_guards():
    with pytest.raises(ValueError, match="gravity_only"):
        eulerian_virial(base())
    with pytest.raises(ValueError, match="inertial"):
        eulerian_virial(base(frame_velocity=VELOCITY))
    with pytest.raises(ValueError, match="outward"):
        virial_surface(triangular_surface(XYZ, FACES[:, ::-1]))
    with pytest.raises(ValueError, match="center"):
        eulerian_virial(base(), gravity_only=True, boundary=surface(center=[1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="fixed surface"):
        eulerian_history({0: budget(0), 1: budget(1, geometry=triangular_surface(XYZ + 1, FACES))}, TIMES)
    with pytest.raises(ValueError, match="unmagnetized"):
        eulerian_virial(base(), gravity_only=True, boundary=surface(), magnetized=False)
    with pytest.raises(ValueError, match="unit"):
        eulerian_virial(base(), gravity_only=True, volume=[1.0])
    with pytest.raises(ValueError, match="symmetric"):
        eulerian_virial(base(), gravity_only=True, feedback=SimArray(np.triu(np.ones((3, 3))), ENERGY))
    with pytest.raises(ValueError, match="either cell"):
        eulerian_virial(
            base(), gravity_only=True, pressure=SimArray([4], PRESSURE), integrated_pressure=SimArray(4, ENERGY)
        )
    with pytest.raises(TypeError):
        virial_surface(mesh(), surface_velocity=SimArray(VELOCITY, SPEED))


def test_fixed_volume_cannot_follow_per_snapshot_transforms():
    row = budget(0)
    row.particles.gravity["transformed"] = True
    with pytest.raises(ValueError, match="fixed axes"):
        eulerian_history({0: row}, TIMES)


def gas():
    require_native()
    s = pynbody.new(gas=1, dm=1, order="gas,dm")
    s["pos"] = SimArray([C, C + 1], "kpc")
    s["mass"] = SimArray([2.0, 10.0], "Msol")
    s["vel"] = SimArray([VELOCITY, ACC], SPEED)
    s.gas["rho"] = SimArray([2.0], DENSITY)
    s.gas["pth"] = SimArray([4.0], PRESSURE)
    s.gas["u"] = SimArray([3.0], "km^2 s^-2")
    s.gas["B"] = np.array([B * 1e6])
    s.gas["kick"] = SimArray([ACC], ACCELERATION)
    return s


def test_gas_field_reduction_masks_and_recipe_replay():
    s = gas()
    op = GasVirial(
        target=np.array([True, False]),
        boundary=surface(),
        magnetic_unit="uG",
        pressure_field="pth",
        feedback_field="kick",
        mass_conserved=True,
        method="direct",
    )
    r = op(s)
    assert r.particles.count == 1 and len(r.particles.sources) == 2
    assert set(r.missing) == {"flux_derivative"}
    np.testing.assert_allclose(r.terms.feedback, np.outer(C, ACC) + np.outer(ACC, C))
    np.testing.assert_allclose(r.terms.magnetic_volume, budget(0).terms.magnetic_volume)
    other = GasVirial(internal_energy_field="u", magnetic_unit="uG")(s)
    np.testing.assert_allclose(r.terms.pressure_volume, other.terms.pressure_volume)
    assert "feedback" in other.missing and "inertia_flux" in other.missing
    replay = CalculatorBase.from_key(op.signature_key)(s)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(json.loads(json.dumps(codec.encode(replay))))
    np.testing.assert_allclose(saved.partial_rhs, r.partial_rhs)
    assert saved.boundary["mesh_id"] == r.boundary["mesh_id"]


def test_cached_derived_fields_do_not_complete_a_gas_budget(monkeypatch):
    s = gas()
    # Simulate a warm reader cache without enabling any scientific derivation.
    original = pynbody.snapshot.SimSnap.is_derived_array

    def cached(sim, name, *args, **kwargs):
        return name in ("pth", "B", "kick") or original(sim, name, *args, **kwargs)

    monkeypatch.setattr(pynbody.snapshot.SimSnap, "is_derived_array", cached)
    row = GasVirial(pressure_field="pth", magnetic_unit="uG", feedback_field="kick")(s)
    assert {"feedback", "pressure_volume", "magnetic_volume"} <= set(row.missing)
    assert row.cell_volume == 1


def test_missing_inputs_and_contradictory_assumptions():
    s = gas()
    with pytest.raises(ValueError, match="only gas"):
        GasVirial(target="all")(s)
    with pytest.raises(ValueError, match="magnetic_unit"):
        GasVirial()(s)
    with pytest.raises(ValueError, match="pressure or internal"):
        GasVirial(pressure_field="pth", internal_energy_field="u")
    with pytest.raises(ValueError, match="no_feedback"):
        GasVirial(feedback_field="kick", no_feedback=True)
    with pytest.raises(ValueError, match="Unwrap"):
        GasVirial(box_size=1)
    del s.gas["rho"]
    r = GasVirial(magnetic_field="unknown", pressure_field="pth", feedback_field="unknown")(s)
    assert r.cell_volume is None
    assert {"magnetic_volume", "pressure_volume", "feedback"} <= set(r.missing)
    u = GasVirial(internal_energy_field="u", magnetic_unit="uG")(s)
    np.testing.assert_allclose(u.terms.pressure_volume, 4 * np.eye(3))


def test_shared_grids_and_pipeline_with_open_isosurface():
    require_native()
    s = pynbody.new(gas=8)
    s["pos"] = SimArray(np.indices((2, 2, 2)).reshape(3, -1).T + 0.5, "kpc")
    s["mass"] = SimArray([3] * 4 + [1] * 4, "Msol")
    s["vel"] = SimArray(np.tile(VELOCITY, (8, 1)), SPEED)
    grid = Bin1D("z", edges=[0, 1, 2]) @ Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    mass = ParticleDeposit(grid)
    flow = VirialSurface(
        source=Pipeline(
            {
                "surface": IsoSurface(2, source=mass),
                "density": mass,
                "velocity": ParticleDeposit(grid, "vel", weight_field="mass"),
            }
        )
    )
    measured = CalculatorBase.from_key(flow.signature_key)(s)
    assert not measured.closed and "boundary" in measured.missing
    assert measured.coverage.advection["coverage"] == 1
    r = GasVirial(boundary=flow, magnetized=False)(s)
    assert "boundary" in r.missing and "advection" in r.terms
    np.testing.assert_allclose(r.terms.advection, measured.terms.advection)
