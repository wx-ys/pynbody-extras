"""Physical inertia and the principal frame of a selected particle distribution."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit, UnitsException

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.core.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import InertiaTensor, PrincipalAxes
from pynbodyext.transforms import ShiftPosTo


def test_tensor_calculate_annotations_resolve_at_runtime():
    hints = get_type_hints(InertiaTensor.calculate)
    assert hints["sim"] is pynbody.snapshot.SimSnap
    assert hints["return"] is SimArray


@pytest.fixture
def particles():
    sim = pynbody.new(star=3, dm=1)
    sim["pos"].units = "kpc"
    sim["mass"].units = "Msol"
    sim.star["pos"][:] = [[3, 0, 0], [0, 2, 0], [0, 0, 1]]
    sim.star["mass"][:] = [1, 1, 1]
    sim.dm["pos"][:] = [1, -2, 3]
    sim.dm["mass"][:] = 2
    return sim


def test_tensor_is_about_current_origin_and_has_signed_cross_terms(particles):
    before = particles["pos"].copy()
    tensor = InertiaTensor()
    shifted = tensor.transform(ShiftPosTo(np.array([1.0, -2.0, 3.0])))
    values = Pipeline({"shifted": shifted, "raw": tensor})(particles.dm)
    np.testing.assert_array_equal(values["shifted"], np.zeros((3, 3)))
    assert isinstance(values["raw"], SimArray)
    assert values["raw"].units == Unit("Msol kpc^2")
    np.testing.assert_array_equal(values["raw"], [[26, 4, -6], [4, 20, 12], [-6, 12, 10]])
    np.testing.assert_array_equal(particles["pos"], before)


def test_principal_frame_rotates_but_principal_moments_do_not(particles):
    tensor = InertiaTensor().filter(FamilyFilter("star"))
    axes = PrincipalAxes(source=tensor)
    rotation = np.array([[1, 2, -2], [2, 1, 2], [2, -2, -1]]) / 3
    for basis in (np.eye(3), rotation):
        particles.star["pos"][:] = np.diag([3.0, 2.0, 1.0]) @ basis.T
        matrix = tensor(particles)
        np.testing.assert_allclose(matrix, basis @ np.diag([5, 10, 13]) @ basis.T, atol=1e-12)
        moments, vectors = axes(particles)
        assert moments.units == matrix.units
        np.testing.assert_allclose(moments, [5, 10, 13])
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(abs(basis.T @ vectors), np.eye(3), atol=1e-12)
        assert np.linalg.det(vectors) == pytest.approx(1.0)


def test_empty_and_degenerate_tensors_have_no_unique_directions(particles):
    particles.star["pos"][:] = np.eye(3)
    calc = PrincipalAxes(source=InertiaTensor())
    with pytest.warns(UserWarning, match="no particles"):
        empty = calc(particles[:0])
    for (moments, axes), expected in ((calc(particles.star), 2), (empty, 0)):
        np.testing.assert_array_equal(moments, [expected] * 3)
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(axes) == pytest.approx(1.0)


def test_negative_principal_moments_are_only_tolerated_at_roundoff_scale(particles):
    particles.dm["pos"][:] = [1, 2, 3]
    particles.dm["mass"][:] = 1
    calc = PrincipalAxes(source=InertiaTensor())
    moments, _ = calc(particles.dm)
    assert np.all(moments >= 0)
    np.testing.assert_allclose(moments, [0, 14, 14], atol=1e-13)
    with pytest.raises(ValueError, match="negative"):
        calc.process(SimArray(np.diag([-1, 2, 3]), "Msol kpc^2"))


def test_thin_particle_distribution_retains_small_moment(particles):
    particles.star["pos"][:] = np.diag([1e10, 1, 1])
    assert InertiaTensor()(particles.star)[0, 0] == 2


def test_cosmological_mass_field_and_axes_survive_replay_and_storage(particles):
    particles.properties.update(a=0.5, h=0.25)
    particles["pos"].units = "kpc a h^-1"
    particles.star["metal_mass"] = SimArray([0.5, 0.5, 0.5], "Msol h^-1")
    tensor = InertiaTensor(mass_field="metal_mass").filter(FamilyFilter("star"))
    calc = PrincipalAxes(source=tensor)
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    store = InMemoryResultStore()
    first = calc.run(particles, store=store)
    hit = replay.run(particles, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    moments, axes = hit.value
    np.testing.assert_allclose(moments.in_units("Msol kpc^2"), [40, 80, 104])
    np.testing.assert_allclose(abs(axes), np.eye(3))


@pytest.mark.parametrize(
    ("field", "value", "reason"), [("mass", -1, "nonnegative"), ("mass", np.nan, "finite"), ("pos", np.inf, "finite")]
)
def test_nonphysical_inputs_are_rejected(particles, field, value, reason):
    particles[field][0] = value
    with pytest.raises(ValueError, match=reason):
        InertiaTensor()(particles)


def test_mass_field_requires_one_mass_per_particle(particles):
    with pytest.raises(ValueError, match="mass_field"):
        InertiaTensor(mass_field="pos")(particles)
    with pytest.raises(UnitsException):
        InertiaTensor(mass_field="x")(particles)


@pytest.mark.parametrize("matrix", [np.ones(3), np.triu(np.ones((3, 3))), np.diag([np.inf, 2, 3])])
def test_axes_reject_invalid_source_matrices(matrix):
    with pytest.raises(ValueError, match="symmetric"):
        PrincipalAxes(source=InertiaTensor()).process(SimArray(matrix, "Msol kpc^2"))


@pytest.mark.parametrize("dtype, scale", [(np.float32, 1e-24), (np.float64, 1e-200), (np.float64, 9e307)])
def test_axes_average_roundoff_in_both_triangles_at_the_input_scale(dtype, scale):
    matrix = np.diag(np.array([1, 1.5, 1.75], dtype=dtype)) * scale
    noise = np.finfo(dtype).eps * scale
    matrix[0, 1], matrix[1, 0] = noise, -noise
    value = SimArray(matrix, "kg m^2")
    original = matrix.copy()
    with np.errstate(over="raise"):
        moments, axes = PrincipalAxes(source=InertiaTensor()).process(value)
    np.testing.assert_array_equal(value, original)
    assert moments.units == value.units
    np.testing.assert_allclose(moments, original.diagonal(), rtol=1e-14, atol=0)
    np.testing.assert_array_equal(abs(axes), np.eye(3))


def test_axes_reconstruct_the_symmetric_part_instead_of_either_triangle():
    matrix = np.array([[2, 0.25, -0.5], [0.25, 2.5, 0.375], [-0.5, 0.375, 3]], dtype=np.float32)
    matrix[0, 1] = np.nextafter(matrix[0, 1], np.float32(1))
    expected = (matrix.astype(float) + matrix.T) / 2
    moments, axes = PrincipalAxes(source=InertiaTensor()).process(SimArray(matrix, "Msol kpc^2"))
    np.testing.assert_allclose(axes @ np.diag(moments) @ axes.T, expected, rtol=1e-13)


def test_single_precision_skew_can_perturb_a_zero_principal_moment():
    matrix = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=np.float32)
    matrix[0, 1] = np.nextafter(np.float32(1), np.float32(2))
    calc = PrincipalAxes(source=InertiaTensor())
    moments, _ = calc.process(SimArray(matrix, "Msol kpc^2"))
    np.testing.assert_allclose(moments, [0, 2, 2], rtol=1e-7)
    matrix[0, 0] -= 1e-3
    with pytest.raises(ValueError, match="negative"):
        calc.process(SimArray(matrix, "Msol kpc^2"))


def test_axes_reject_significant_skew_even_in_tiny_or_integer_matrices():
    small = np.eye(3) * 1e-40
    small[0, 1] = 1e-48
    # A float64 cast would erase this mismatch.
    large = np.eye(3, dtype=np.int64) * 2**54
    large[0, 1], large[1, 0] = 2**53, 2**53 + 1
    for matrix in (small, large):
        with pytest.raises(ValueError, match="symmetric"):
            PrincipalAxes(source=InertiaTensor()).process(SimArray(matrix, "kg m^2"))


def test_axes_require_inertia_dimensions_and_preserve_compatible_units():
    calc = PrincipalAxes(source=InertiaTensor())
    moments, _ = calc.process(SimArray(np.diag([2, 3, 4]), "kg m^2"))
    assert moments.units == Unit("kg m^2")
    with pytest.raises(UnitsException):
        calc.process(SimArray(np.eye(3), "kg"))


def test_gadget_view_agrees_with_direct_particle_sum(subfind):
    view = subfind.gas[np.arange(0, 1024, 2)]
    positions = np.asarray(view["pos"].in_units("kpc"), dtype=float)
    masses = np.asarray(view["mass"].in_units("Msol"), dtype=float)
    expected = sum(m * ((p @ p) * np.eye(3) - np.outer(p, p)) for p, m in zip(positions, masses, strict=True))
    np.testing.assert_allclose(InertiaTensor()(view), expected, rtol=1e-6)
