"""Snapshot adapters share one solver preparation and preserve physical units."""

import ast
import inspect

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

require_native()

from pynbodyext.gravity import Gravity, KernelKind, calculate_acceleration, calculate_potential, pyn_gravity


def test_snapshot_adapter_has_one_solver_construction_site():
    tree = ast.parse(inspect.getsource(pyn_gravity))
    builds = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Gravity"
    ]
    assert len(builds) == 1, f"Snapshot solver configuration is duplicated at lines {builds}"


@pytest.fixture
def point_mass():
    sim = pynbody.new(dm=1)
    sim["pos"] = SimArray(np.zeros((1, 3)), "kpc")
    sim["mass"] = SimArray([1e10], "Msol")
    return sim


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_snapshot_targets_and_softening_use_the_source_length_unit(point_mass, method):
    options = {
        "positions": SimArray([[3000.0, 0.0, 0.0]], "pc"),
        "softening": SimArray([4000.0], "pc"),
        "kernel": KernelKind.Plummer,
        "method": method,
        "theta": 0.5,
        "threads": 1,
    }
    potential = calculate_potential(point_mass, **options)
    acceleration = calculate_acceleration(point_mass, **options)

    # The Plummer radius is sqrt(3² + 4²) kpc.
    assert potential.sim is acceleration.sim is point_mass
    assert potential.units == units.Unit("km**2 s**-2")
    assert acceleration.units == units.Unit("km s**-2")
    gm = 1e10 * units.G * units.Msol
    phi = -(gm / units.kpc).in_units(potential.units) / 5
    ax = -(gm / units.kpc**2).in_units(acceleration.units) * 3 / 5**3
    np.testing.assert_allclose(np.asarray(potential), [phi], atol=0)
    np.testing.assert_allclose(np.asarray(acceleration), [[ax, 0.0, 0.0]], atol=0)


@pytest.mark.parametrize("calculate,shape", [(calculate_potential, (1,)), (calculate_acceleration, (1, 3))])
def test_snapshot_self_evaluation_and_unknown_method(point_mass, calculate, shape):
    np.testing.assert_array_equal(np.asarray(calculate(point_mass, threads=1)), np.zeros(shape))
    with pytest.raises(ValueError, match="Unknown method: bogus"):
        calculate(point_mass, method="bogus")


@pytest.mark.parametrize(
    "calculate, quantity, power", [(calculate_potential, "potentials", 1), (calculate_acceleration, "accelerations", 2)]
)
def test_snapshot_tree_options_reach_the_native_solver(calculate, quantity, power):
    # Subdivide far enough that changing order, theta or leaf capacity changes the result.
    n = 400
    theta = 0.85
    sim = pynbody.new(dm=n)
    sim["pos"] = SimArray(np.random.default_rng(3).normal(size=(n, 3)), "kpc")
    sim["mass"] = SimArray(np.ones(n), "Msol")
    options = {"leaf_capacity": 63, "multipole_order": 1}
    reference = Gravity(sim["pos"], sim["mass"], **options).tree
    native = getattr(reference, f"compute_{quantity}")(theta, 1)
    result = calculate(sim, method="tree", theta=theta, threads=1, **options)
    expected = native * (units.G * units.Msol / units.kpc**power).in_units(result.units)
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("calculate", [calculate_potential, calculate_acceleration])
def test_snapshot_converts_detached_lengths_in_cosmological_context(point_mass, calculate):
    point_mass.properties.update(a=0.5, h=0.25)
    point_mass["pos"].units = "kpc a h^-1"
    options = {"method": "direct", "kernel": KernelKind.Plummer, "threads": 1}
    reference = calculate(point_mass, np.array([[1.5, 0, 0]]), softening=2.0, **options)
    points = SimArray([[3.0, 0, 0]], "kpc")
    soft = SimArray([4000.0], "pc")
    measured = calculate(point_mass, points, softening=soft, **options)
    np.testing.assert_allclose(measured, reference)
    assert points.units == units.kpc and soft.units == units.pc


@pytest.mark.parametrize("calculate", [calculate_potential, calculate_acceleration])
def test_unknown_snapshot_solver_options_fail_by_name(point_mass, calculate):
    with pytest.raises(TypeError, match="thetta"):
        calculate(point_mass, thetta=0.2, threads=1)


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("calculate", [calculate_potential, calculate_acceleration])
def test_snapshot_promotes_before_scaling_nearby_float32_targets(point_mass, method, calculate):
    # Both integers in pc are exactly representable in single precision.
    # Scaling in that precision nearly doubles the inferred 1 pc separation.
    point_mass["pos"][0, 0] = 10_000.0
    x = SimArray(np.array([[10_000_001, 0, 0]], dtype=np.float32), "pc")
    h = SimArray(np.array([0.75], dtype=np.float32), "pc")
    options = {"method": method, "kernel": KernelKind.Plummer}
    expected = calculate(point_mass, np.array([[10_000.001, 0, 0]]), softening=0.00075, **options)
    actual = calculate(point_mass, x, softening=h, **options)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-11, atol=0)
    assert x.dtype == h.dtype == np.float32 and x.units == h.units == units.pc
