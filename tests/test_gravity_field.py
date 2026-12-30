"""Array and snapshot contracts for prepared particle fields."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

require_native()

from pynbodyext.gravity import Gravity, KernelKind, calculate_acceleration, calculate_gravity, calculate_potential

ALL = ("potential", "acceleration", "tidal")


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("law", [KernelKind.Spline, KernelKind.Plummer])
def test_matched_potential_and_joint_fields(method, law):
    rng = np.random.default_rng(52)
    x, m, h = rng.random((81, 3)), rng.random(81), rng.random(81) / 2
    gravity = Gravity(x, m, h, law)
    field = gravity.prepare(method, theta=0, block_size=7, threads=1)
    expected = gravity.solve(method="direct", quantities=ALL)
    result = field.evaluate(quantities=ALL)
    rows = np.array([8, 5, 0, 52, 52, 9, 12, 62])[::-1]
    subset = field.evaluate(x[rows], source_indices=rows, target_softening=h[rows], quantities=ALL)
    for key in ALL:
        np.testing.assert_allclose(getattr(result, key), getattr(expected, key), atol=2e-12)
        np.testing.assert_allclose(getattr(subset, key), getattr(expected, key)[rows], atol=2e-12)
    assert result.diagnostics["self_query"] and not subset.diagnostics["self_query"]
    np.testing.assert_allclose(
        gravity.direct_potentials(x[rows], source_indices=rows, target_softening=h[rows]), expected.potential[rows]
    )
    with pytest.raises(ValueError, match="match target"):
        field.evaluate(x[rows] + 1, source_indices=rows)


@pytest.mark.parametrize("law", [KernelKind.Spline, KernelKind.Plummer])
def test_tidal_jacobian_at_spline_breaks_and_centre(law):
    g = Gravity(np.zeros((1, 3)), np.array([2.0]), 1.0, law)
    x = np.array([[0, 0, 0], [0.3, 0.4, 0], [0, -0.6, 0.8], [2, 3, 1], [0.01, -0.02, -0.03]])
    actual = g.solve(x, method="direct", quantities="tidal")
    assert actual.potential is None and actual.acceleration is None
    dx = 3e-6
    for i, d in enumerate(np.eye(3) * dx):
        diff = (g.direct_accelerations(x + d) - g.direct_accelerations(x - d)) / (2 * dx)
        np.testing.assert_allclose(actual.tidal[:, :, i], diff, rtol=2e-8, atol=3e-9)
    np.testing.assert_array_equal(actual.tidal, actual.tidal.transpose(0, 2, 1))


def test_nearest_image_is_an_explicitly_different_field():
    x = np.array([[0.125, 0, 0], [0.875, 0, 0]])
    g = Gravity(x, np.array([2.0, 1.0]))
    nearest = g.solve(method="direct", box_size=1)
    assert nearest.diagnostics["boundary"] == "nearest_image"
    np.testing.assert_allclose(nearest.potential, [-4, -8])
    np.testing.assert_allclose(nearest.acceleration[:, 0], [-16, 32])
    np.testing.assert_allclose(g.solve().potential, [-4 / 3, -8 / 3])
    with pytest.raises(ValueError, match="boundary"):
        g.solve(method="direct", boundary="periodic", box_size=1)
    with pytest.raises(ValueError, match="box_size"):
        g.solve(method="tree", box_size=1)


def test_snapshot_joint_results_use_one_cosmological_context():
    s = pynbody.new(dm=2)
    s.properties.update(a=0.5, h=0.25)
    s["pos"] = SimArray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "kpc a h^-1")
    s["mass"] = SimArray([2.0, 1.0], "Msol")
    settings = {
        "method": "direct",
        "kernel": KernelKind.Plummer,
        "softening": SimArray(0.1, "kpc"),
        "target_softening": SimArray([4.0], "kpc"),
        "source_indices": [1],
        "box_size": SimArray(20.0, "kpc"),
    }
    x = SimArray([[2.0, 0.0, 0.0]], "kpc")
    out = calculate_gravity(s, x, quantities=ALL, **settings)
    assert out.diagnostics["box_size"] == 10
    assert out.tidal.units == units.Unit("s^-2")
    np.testing.assert_allclose(out.acceleration, calculate_acceleration(s, x, **settings))
    np.testing.assert_allclose(out.potential, calculate_potential(s, x, **settings))
    factor = (units.G * units.Msol / units.kpc**3).in_units("s^-2")
    np.testing.assert_allclose(np.asarray(out.tidal[0]), factor * 2 / 20**1.5 * np.diag([-0.4, -1, -1]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_size": 0},
        {"threads": True},
        {"threads": -1},
        {"multipole_order": 6},
        {"theta": np.nan},
        {"leaf_capacity": 0},
    ],
)
def test_invalid_solver_configuration(kwargs):
    with pytest.raises(ValueError):
        Gravity(np.ones((1, 3)), np.ones(1)).prepare(**kwargs)


def test_empty_sources_and_explicit_tracers():
    result = Gravity(np.empty((0, 3)), np.empty(0)).solve(np.ones((7, 3)), quantities=ALL)
    np.testing.assert_array_equal(result.tidal, np.zeros((7, 3, 3)))
    g = Gravity(np.zeros((1, 3)), np.ones(1))
    assert g.solve(np.empty((0, 3))).potential.shape == (0,)
    assert g.solve().potential[0] == 0
    assert np.isneginf(g.solve(g.pos).potential[0])
    with pytest.raises(ValueError, match="quantities"):
        g.solve(quantities="other")


def test_absolute_force_acceptance_converts_with_comoving_snapshot_units():
    s = pynbody.new(dm=3)
    s["pos"] = SimArray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], "kpc a h^-1")
    s["mass"] = SimArray([2.0, 1.0, 1.0], "1e10 Msol h^-1")
    s.properties.update(a=0.5, h=0.75)
    length = (0.5 / 0.75) * units.kpc
    mass = (1e10 / 0.75) * units.Msol
    physical = (units.G * mass / length**2).in_units("km s^-2")
    r = calculate_gravity(s, method="fmm", atol=SimArray(0.01 * physical, "km s^-2"))
    np.testing.assert_allclose(r.diagnostics["atol"], 0.01, rtol=2e-14)
    with pytest.raises(ValueError, match="scalar acceleration"):
        calculate_gravity(s, method="fmm", atol=SimArray([0.01], "km s^-2"))


def test_gravity_docstrings_run_independently():
    import doctest

    from pynbodyext import gravity

    for module in (gravity, gravity.base, gravity._solver, gravity._contract, gravity.pyn_gravity):
        result = doctest.testmod(module)
        assert result.attempted and not result.failed, module.__name__


@pytest.mark.parametrize(
    "method, symbol",
    [
        ("direct", "particle_field"),
        ("tree", "Octree.field"),
        ("fmm", "walk_field"),
        ("pm", "gravity_deposit"),
        ("ewald", "GravityModes"),
        ("p3m", "GravityCells"),
    ],
)
def test_missing_new_kernel_on_an_older_extension_only_affects_selected_calls(monkeypatch, method, symbol):
    from pynbodyext import _native

    g = Gravity([[1.0, 0, 0]], [1.0])
    root, _, member = symbol.partition(".")
    if member:
        monkeypatch.setattr(_native, root, type("OlderOctree", (), {}))
    else:
        monkeypatch.delattr(_native, root)
    x = [[0.0, 0, 0]]
    kwargs = {"box_size": 2.0} if method in ("pm", "ewald", "p3m") else {}
    with pytest.raises(ImportError, match="Rebuild") as missing:
        g.solve(x, method=method, **kwargs)
    assert symbol in str(missing.value)
    assert missing.value.name == "pynbodyext._native"
    assert g.direct_potentials(x)[0] == g.tree_potentials(x)[0] == -1
