"""Spherical overdensity solutions in a centred particle sample."""

import numpy as np
import pynbody
import pytest
from pynbody.analysis.cosmology import rho_crit

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import VirialRadius


def centred(direction, multiple, rho_def="critical"):
    sim = pynbody.new(dm=6)
    sim.properties.update(a=1.0, h=0.7, omegaM0=0.3, omegaL0=0.7)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["pos"][:] = np.outer([-10, -7, -1, 1, 7, 10], np.asarray(direction) / np.linalg.norm(direction))
    target = 200 * rho_crit(sim, z=0) * (0.3 if rho_def == "matter" else 1.0)
    m = 4 * np.pi / 3 * target / 2
    second = 9**3 - 5.3**3 if multiple else 1.0
    sim["mass"][:] = [1.0, m * second, m * 5.3**3, m * 5.3**3, m * second, 1.0]
    return sim, target


@pytest.mark.parametrize("rho_def", ["critical", "matter"])
@pytest.mark.parametrize("direction", [(1, 0, 0), (1, 1, 1)])
def test_ambiguous_radius_requires_recipe_choice(direction, rho_def):
    sim, target = centred(direction, True, rho_def)
    with pytest.raises(ValueError, match=r"Multiple.*5\.3.*9"):
        VirialRadius(200.0, rho_def)(sim)
    recipes = [VirialRadius(200.0, rho_def, root=r) for r in ("unique", "inner", "outer")]
    assert len({r.signature_key for r in recipes}) == 3
    assert recipes[0].signature_version == 1
    for calc, expected in zip(recipes[1:], (5.3, 9.0), strict=True):
        radius = CalculatorBase.from_key(calc.signature_key)(sim)
        assert radius == pytest.approx(expected, rel=1e-12)
        assert sim["mass"][sim["r"] < radius].sum().item() / (4 * np.pi / 3 * radius**3) == pytest.approx(target)


@pytest.mark.parametrize("direction", [(1, 0, 0), (1, 1, 1)])
def test_single_solution_keeps_pynbody_density_accuracy(direction):
    sim, target = centred(direction, False)
    radius = VirialRadius(200.0)(sim)
    assert radius == pytest.approx(5.3, rel=0.001)
    assert sim["mass"][sim["r"] < radius].sum().item() / (4 * np.pi / 3 * radius**3) == pytest.approx(target, rel=0.001)


def test_invalid_parameters_or_insufficient_coverage():
    with pytest.raises(ValueError, match="root"):
        VirialRadius(root="nearest")
    for bad in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="overdensity"):
            VirialRadius(bad)
    sim, _ = centred((1, 0, 0), False)
    sim["mass"][:] = 1e18
    with pytest.raises(ValueError, match="No .*radius"):
        VirialRadius()(sim)
    sim["mass"][0] = -1
    with pytest.raises(ValueError, match="mass"):
        VirialRadius()(sim)


def test_shell_endpoint_uses_strict_interior_and_ignores_input_order():
    from pynbodyext.kernels.radial import overdensity_roots

    radius = np.array([1, 2, 1])
    mass = np.array([3.0, 19.0, 5.0])
    for rows in ([0, 1, 2], [2, 0, 1]):
        roots, limit = overdensity_roots(radius[rows], mass[rows], 3 / (4 * np.pi))
        assert limit == 4
        np.testing.assert_allclose(roots, [[1, 2, 2], [2, 3, 4]])
    with pytest.raises(ValueError):
        overdensity_roots(radius, np.ma.array(mass, mask=[False, True, False]), 1.0)
    with pytest.raises(ValueError):
        overdensity_roots(radius, mass, 0.0)


def test_single_root_after_a_central_cavity():
    sim, target = centred((1, 0, 0), False)
    sim["pos"][:, 0] = [-10, -7, -4, 4, 7, 10]
    sim["mass"][:] = [0, 0, 1, 1, 0, 0]
    sim["mass"][2:4] = 4 * np.pi / 3 * target * 4.5**3 / 2
    assert VirialRadius(200.0)(sim) == pytest.approx(4.5, rel=0.001)


@pytest.mark.parametrize("rho_def", ["critical", "matter"])
def test_nonzero_redshift_and_cosmological_units(rho_def):
    sim, original_density = centred((1, 1, 1), True, rho_def)
    sim.properties["a"] = 0.5
    sim["pos"].units = "a kpc h^-1"
    sim["mass"].units = "Msol h^-1"
    density = rho_crit(sim, z=1) if rho_def == "critical" else 0.3 * 8 * rho_crit(sim, z=0)
    sim["mass"][:] *= 200 * density / original_density
    for root, expected in (("inner", 5.3), ("outer", 9.0)):
        measurement = VirialRadius(200.0, rho_def, root=root)
        assert measurement(sim) == pytest.approx(expected)
        assert measurement(sim[[4, 2, 1, 0, 3, 5]]) == pytest.approx(expected)


def test_rotated_solution_on_a_shell_uses_the_interior_mass():
    rng = np.random.default_rng(106)
    for direction in rng.normal(size=(18, 3)):
        sim, density = centred(direction, True)
        m = 4 * np.pi / 3 * density / 2
        sim["mass"][:] = [1.0, m * (9**3 - 7**3), m * 7**3, m * 7**3, m * (9**3 - 7**3), 1.0]
        with pytest.raises(ValueError, match="Multiple"):
            VirialRadius(200.0)(sim)
        radius = VirialRadius(200.0, root="inner")(sim)
        assert radius == pytest.approx(7.0)
        assert np.count_nonzero(sim["r"] < radius) == 2


def test_resolved_shell_offsets_are_not_snapped_to_equality():
    from pynbodyext.kernels.radial import overdensity_roots

    for delta, expected in ((-1e-10, [2.0, 3.0]), (1e-10, [3.0])):
        radius = np.array([1.0, 2.0 - delta])
        roots, _ = overdensity_roots(radius, np.array([8.0, 19.0]), 3 / (4 * np.pi))
        np.testing.assert_array_equal(roots[:, 1], expected)
