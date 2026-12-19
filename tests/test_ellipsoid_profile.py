"""Independent shape and rotation checks in a common physical frame."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.calculate import Bin1D, CalculatorBase, InMemoryResultStore, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import AngMomVec
from pynbodyext.properties.shape import EllipsoidProfile, KappaCo
from pynbodyext.transforms import ShiftVelTo


def stars(xyz):
    sim = pynbody.new(star=len(xyz))
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["pos"][:] = xyz
    sim["mass"][:] = 1
    return sim


ROT = np.array([[1, 2, -2], [2, 1, 2], [2, -2, -1]], float) / 3


@pytest.mark.parametrize("basis", [np.eye(3), ROT])
@pytest.mark.parametrize("shell", ["major", "volume"])
def test_rotated_ellipsoid_and_replay(basis, shell):
    xyz = np.array([[3, 0, 0], [0, 2, 0], [0, 0, 1]], float)
    sim = stars(np.vstack([xyz, -xyz]) @ basis.T)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "kpc a h^-1"
    calc = EllipsoidProfile(Bin1D("r", edges=[0, 4, 7]), shell=shell, min_particles=6).filter(FamilyFilter("star"))
    store = InMemoryResultStore()
    live = calc.run(sim, store=store)
    hit = CalculatorBase.from_key(calc.signature_key).run(sim, store=store)
    assert hit.from_store and hit.store_ref == live.store_ref
    out = hit.value
    np.testing.assert_allclose(out["r_max"].in_units("pc"), [8000, 14000])
    np.testing.assert_array_equal(out["count"], [6, 0])
    np.testing.assert_array_equal(out["converged"], [True, False])
    np.testing.assert_allclose(out["b_over_a"], [2 / 3, np.nan], rtol=1e-14)
    np.testing.assert_allclose(out["c_over_a"], [1 / 3, np.nan], rtol=1e-14)
    axes = out["axes"]
    np.testing.assert_allclose(abs(basis.T @ axes[0]), np.eye(3), atol=1e-14)
    assert np.linalg.det(axes[0]) == pytest.approx(1)
    assert np.isnan(axes[1]).all()


def test_membership_is_recomputed_and_iteration_limit_is_visible():
    # Two interlopers inside the initial sphere are outside the flattened ellipsoid.
    x = np.array([[3.0, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, 3.5]])
    sim = stars(np.vstack([x, -x]))
    sim["mass"][[3, 7]] = 0.001
    bins = Bin1D("r", edges=[0, 4])
    out = EllipsoidProfile(bins, min_particles=5)(sim)
    assert out["converged"][0] and out["count"][0] == 6
    assert out["iterations"][0] >= 2
    assert out["c_over_a"][0] == pytest.approx(1 / 3)
    for kwargs in ({"min_particles": 5, "max_iterations": 1}, {"min_particles": 7}):
        fail = EllipsoidProfile(bins, **kwargs)(sim)
        assert not fail["converged"][0] and np.isnan(fail["b_over_a"][0])


def test_singular_and_degenerate_axes_and_boundary():
    sim = stars(np.eye(3))
    for include in (True, False):
        out = EllipsoidProfile(Bin1D("r", edges=[0, 1], include_rightmost=include), min_particles=3)(sim)
        assert out["count"][0] == (3 if include else 0)
        assert out["converged"][0] == include
        assert np.isnan(out["axes"]).all()
        if include:
            assert out["c_over_a"][0] == 1
    sim["pos"][:] = [[1, 0, 0], [1, 1, 0], [1, -1, 0]]
    out = EllipsoidProfile(Bin1D("r", edges=[0, 2]), min_particles=3)(sim)
    assert not out["converged"][0] and np.isnan(out["c_over_a"][0])


def test_thin_ellipsoid_keeps_small_singular_value():
    sim = stars(np.diag([1e9, 2, 1]))
    out = EllipsoidProfile(Bin1D("r", edges=[0, 2e9]), min_particles=3)(sim)
    np.testing.assert_allclose(out["c_over_a"], [1e-9], atol=0, rtol=1e-14)


def test_kappa_co_aligned_tilted_and_on_axis():
    # Two prograde stars, two retrograde stars and one polar star.
    pos = np.array([[1, 0, 0], [-1, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 2.0]])
    vel = np.array([[0, 2, 0], [0, -2, 0], [0, -1, 0], [0, 1, 0], [0, 3, 0.0]])
    for rotation in (np.eye(3), ROT):
        sim = stars(pos @ rotation.T)
        sim["vel"][:] = vel @ rotation.T
        spin = rotation[:, 2]
        calc = Pipeline({"pro": KappaCo(spin), "retro": KappaCo(-spin)})
        out = CalculatorBase.from_key(calc.signature_key)(sim)
        assert out["pro"] == pytest.approx(8 / 19, abs=1e-14)
        assert out["retro"] == pytest.approx(2 / 19, abs=1e-14)
        assert KappaCo(AngMomVec())(sim[:4]) == pytest.approx(0.8)
        np.testing.assert_allclose(sim["pos"], pos @ rotation.T)


def test_kappa_co_repeated_indices_and_scale_invariance():
    sim = stars([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
    sim["mass"][:] = [7, 3, 0]
    for scale in [1e180, 1e-180]:
        sim["vy"][:] = np.array([2.0, -1.0, 0.0]) * scale
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            assert KappaCo()(sim[[0, 1, 1, 2]]) == pytest.approx(28 / 34)
    sim["vel"][:] = 0
    assert np.isnan(KappaCo()(sim))
    with pytest.raises(ValueError, match="vector"):
        KappaCo((0, 0, 0))(sim)


@pytest.mark.parametrize(
    "opts",
    [
        {"tolerance": 0},
        {"tolerance": np.inf},
        {"min_particles": 2},
        {"min_particles": True},
        {"max_iterations": 0},
        {"max_iterations": 0.1},
        {"shell": "other"},
    ],
)
def test_invalid_fitting_options(opts):
    with pytest.raises(ValueError):
        EllipsoidProfile(Bin1D("r", edges=[0, 2]), **opts)


def test_kappa_co_reference_has_angular_momentum_units_in_shifted_frame():
    sim = stars([[1, 0, 0], [-3, 0, 0]])
    sim["vy"][:] = [4, 2]
    calc = KappaCo(AngMomVec())
    shifted = calc.transform(ShiftVelTo(np.array([0, 3.0, 0])))
    # The Pipeline owns restoration. The bulk motion flips the net spin.
    out = Pipeline({"rest": shifted, "stream": calc})(sim)
    assert out["rest"] == pytest.approx(1)
    assert out["stream"] == pytest.approx(4 / 20)
    np.testing.assert_array_equal(sim["vy"], [4, 2])
    with pytest.raises(UnitsException):
        KappaCo(SimArray([0, 0, 1], "km s^-1"))(sim)


def test_supplied_radial_field_uses_different_length_units():
    sim = stars(np.diag([3.0, 2.0, 1.0]))
    sim["r"] = SimArray([3000.0, 2000.0, 1000.0], "pc")
    out = EllipsoidProfile(Bin1D("r", edges=[0, 500, 4000]), min_particles=3)(sim)
    np.testing.assert_array_equal(out["count"], [0, 3])
    np.testing.assert_allclose(out["r_max"], [0.5, 4])
    assert out["c_over_a"][1] == pytest.approx(1 / 3)


def test_equal_volume_shell_can_grow_along_the_long_axis():
    x = np.array([[3.0, 0, 0], [0, 2, 0], [0, 0, 1], [5, 0, 0]])
    sim = stars(np.vstack([x, -x]))
    bins = Bin1D("r", edges=[0, 4])
    major = EllipsoidProfile(bins, min_particles=5)(sim)
    volume = EllipsoidProfile(bins, shell="volume", min_particles=5)(sim)
    assert major["count"][0] == 6 and volume["count"][0] == 8
    assert major["c_over_a"][0] == pytest.approx(1 / 3)
    assert volume["c_over_a"][0] == pytest.approx(1 / np.sqrt(34))


def test_frame_and_physical_validation():
    sim = stars(np.eye(3))
    shift = ShiftVelTo(np.array([1.0, 0, 0]))
    with pytest.raises(ValueError, match="reference"):
        KappaCo(AngMomVec().transform(shift))
    with pytest.raises(ValueError, match="bins"):
        EllipsoidProfile(Bin1D("rxy", edges=[0, 2]))(sim)
    with pytest.raises(ValueError, match="units"):
        EllipsoidProfile(Bin1D("r", edges=SimArray([0, 1000], "pc")))(sim)
    sim["mass"][1] = -1
    for calc in [KappaCo(), EllipsoidProfile(Bin1D("r", edges=[0, 2]))]:
        with pytest.raises(ValueError, match="nonnegative"):
            calc(sim)
    sim["mass"][:] = 1
    sim["vel"].units = "kpc"
    with pytest.raises(UnitsException):
        KappaCo()(sim)
