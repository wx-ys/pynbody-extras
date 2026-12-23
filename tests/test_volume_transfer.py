"""Analytic slabs and ragged rays for the volume transfer function."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.volume.transfer import TransferFunction


def test_velocity_layers_are_immutable_unit_aware_and_additive():
    color = [1, 0, 0]
    base = TransferFunction().gaussian(
        "vlos",
        center="-160 km s^-1",
        sigma="82 km s^-1",
        color="blue",
        weight_field="density",
        reference="1e7 Msol kpc^-3",
    )
    both = base.tophat("vlos", lower="-160 km s^-1", upper="-100 km s^-1", color=color, strength=3)
    color[0] = 0
    assert both.fields == ("vlos", "density")
    data = {"vlos": SimArray([-160000, -78000], "m s^-1"), "density": SimArray([0.02, 0.01], "Msol pc^-3")}
    rgb, trans, path = both.compose(data, np.array([0.5, 2]), np.array([0, 1, 2]))
    np.testing.assert_allclose(rgb, [[1.5, 0, 1], [0, 0, 2 * np.exp(-0.5)]])
    np.testing.assert_equal(trans, [1, 1])
    np.testing.assert_equal(path, [0.5, 2])
    rgb, _, _ = base.compose(data, np.array([0.5, 2]), np.array([0, 2]))
    np.testing.assert_allclose(rgb, [[0, 0, 1 + 2 * np.exp(-0.5)]])


@pytest.mark.parametrize("tau", [0.0, 1e-16, 0.9, 1e3])
def test_uniform_slab_is_independent_of_segment_count(tau):
    tf = (
        TransferFunction()
        .constant(color="white", strength=2)
        .opacity("density", reference="1 Msol kpc^-3", strength=tau / 2)
    )
    lengths = np.r_[2.0, np.full(9, 2.0 / 9)]
    data = {"density": SimArray(np.ones(10), "Msol kpc^-3")}
    rgb, trans, valid = tf.compose(data, lengths, np.array([0, 0, 1, 1, 10, 10]))
    intensity = 4 * (-np.expm1(-tau) / tau if tau else 1)
    np.testing.assert_allclose(rgb, np.outer([0, intensity, 0, intensity, 0], np.ones(3)), atol=0)
    np.testing.assert_allclose(trans, [1, np.exp(-tau), 1, np.exp(-tau), 1])
    np.testing.assert_allclose(valid, [0, 2, 0, 2, 0])


def test_front_to_back_transfer_resets_even_after_an_opaque_ray():
    tf = TransferFunction().constant(color="red", weight_field="j", reference=1).opacity("a", reference=1)
    fields = {"j": SimArray([0, 0, 1, 1, 0], "1"), "a": SimArray([1e20, 2, 0, 0, 2], "1")}
    rgb, trans, _ = tf.compose(fields, np.ones(5), np.array([0, 1, 3, 5]))
    np.testing.assert_allclose(rgb, [[0, 0, 0], [np.exp(-2), 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(trans, [0, np.exp(-2), np.exp(-2)])


def test_ragged_rays_match_independent_back_to_front_recurrence():
    rng = np.random.default_rng(123)
    offsets = np.r_[0, np.cumsum(rng.integers(0, 31, 50))]
    size = offsets[-1]
    lengths = rng.uniform(0.01, 2, size)
    j = rng.random(size)
    alpha = 10.0 ** rng.uniform(-12, 1, size)
    tf = TransferFunction().constant(color="red", weight_field="j", reference=1).opacity("a", reference=1)
    fields = {"j": SimArray(j, "1"), "a": SimArray(alpha, "1")}
    rgb, _, _ = tf.compose(fields, lengths, offsets)
    expected = np.zeros(len(offsets) - 1)
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        for k in reversed(range(start, stop)):
            tau = alpha[k] * lengths[k]
            expected[i] = expected[i] * np.exp(-tau) - j[k] * np.expm1(-tau) / alpha[k]
    np.testing.assert_allclose(rgb[:, 0], expected, rtol=2e-14)


def test_missing_velocity_and_vacuum_have_distinct_coverage():
    tf = TransferFunction().gaussian("v", center=0, sigma=1, color="red", weight_field="rho", reference=1)
    tf = tf.opacity("rho", reference=1)
    fields = {"rho": SimArray([0, 1, np.nan, 1], "1"), "v": SimArray([np.nan, np.nan, 1, 0], "1")}
    rgb, trans, length = tf.compose(fields, np.ones(4), np.array([0, 1, 2, 3, 4]))
    np.testing.assert_allclose(rgb[:, 0], [0, 0, 0, -np.expm1(-1)])
    np.testing.assert_allclose(trans, [1, 1, 1, np.exp(-1)])
    np.testing.assert_equal(length, [1, 0, 0, 1])


def test_log_response_and_opacity_preserve_the_reference_scale():
    tf = TransferFunction().gaussian("T", center="100 K", sigma=1, log=True, color="#ff0000")
    tf = tf.opacity("rho", reference=10, log=True)
    fields = {"T": SimArray([100, 1000, 0], "K"), "rho": SimArray([10, 0, 30], "1")}
    rgb, trans, length = tf.compose(fields, np.ones(3), np.arange(4))
    np.testing.assert_allclose(trans, np.exp([-1, 0, -2]))
    np.testing.assert_allclose(rgb[:, 0], [-np.expm1(-1), np.exp(-0.5), 0])
    np.testing.assert_equal(length, [1, 1, 1])


def test_empty_rays_and_bad_inputs():
    tf = TransferFunction().constant(color="red")
    rgb, trans, path = tf.compose({}, np.empty(0), np.array([0, 0, 0]))
    np.testing.assert_equal(rgb, np.zeros((2, 3)))
    np.testing.assert_equal(trans, [1, 1])
    np.testing.assert_equal(path, [0, 0])
    for offsets in ([1, 2], [0, 2, 1, 2], [0.0, 2.0], [0, 1]):
        with pytest.raises(ValueError, match="offset"):
            tf.compose({}, np.ones(2), np.array(offsets))
    with pytest.raises(ValueError, match="length"):
        tf.compose({}, np.array([-1]), np.array([0, 1]))
    with pytest.raises(ValueError, match="sigma"):
        tf.gaussian("temp", center=1, sigma=0, color="white")
    with pytest.raises(ValueError, match="reference"):
        tf.constant(color="white", weight_field="rho")
    with pytest.raises(ValueError, match="reference"):
        tf.opacity("rho", reference=0)
    with pytest.raises(ValueError, match="strength"):
        tf.opacity("rho", reference=1, strength=-1)
    with pytest.raises(ValueError, match="color"):
        tf.constant(color=(2, 0, 0))
    tf = tf.opacity("rho", reference="1 Msol kpc^-3")
    with pytest.raises(KeyError, match="rho"):
        tf.compose({}, np.ones(2), np.array([0, 2]))
    for rho in (SimArray([-1, 2], "Msol kpc^-3"), SimArray([1, 2], "K"), SimArray([1], "Msol kpc^-3")):
        with pytest.raises(ValueError, match="rho"):
            tf.compose({"rho": rho}, np.ones(2), np.array([0, 2]))


def test_invalid_layers_cannot_silently_become_uniform_emission():
    tf = TransferFunction()
    with pytest.raises(ValueError, match="field"):
        tf.gaussian(None, center=0, sigma=1, color="blue")
    with pytest.raises(ValueError, match="field"):
        tf.tophat(None, lower=0, upper=1, color="red")
    with pytest.raises(ValueError, match="strength"):
        tf.constant(color="orange", strength=np.array([0.5]))
    with pytest.raises(ValueError, match="reference"):
        tf.opacity("rho", reference=None)


def test_length_units_and_masked_geometry():
    tf = TransferFunction().constant(color="red")
    offsets = np.array([0, 1])
    rgb, _, length = tf.compose({}, SimArray([1000.0], "pc"), offsets)
    np.testing.assert_allclose(rgb, [[1, 0, 0]])
    np.testing.assert_allclose(length, [1])
    with pytest.raises(ValueError, match="length"):
        tf.compose({}, SimArray([1.0], "K"), offsets)
    with pytest.raises(ValueError, match="length"):
        tf.compose({}, np.ma.array([1.0], mask=[True]), offsets)
    with pytest.raises(ValueError, match="offset"):
        tf.compose({}, np.ones(1), np.ma.array(offsets, mask=[False, True]))


def test_masked_samples_survive_unit_conversion():
    tf = TransferFunction().constant(color="blue", weight_field="w", reference=1)
    tf = tf.tophat("x", lower="0 kpc", upper="1 kpc", color="red")
    fields = {
        "w": np.ma.array([1, 999, 2], mask=[0, 1, 0]),
        "x": np.ma.array(SimArray([500, 500, 500], "pc"), mask=[0, 0, 1]),
    }
    rgb, _, length = tf.compose(fields, np.ones(3), np.array([0, 3]))
    np.testing.assert_allclose(rgb, [[1, 0, 1]])
    np.testing.assert_allclose(length, [1])


@pytest.mark.parametrize(
    "tf",
    [
        TransferFunction().opacity("t", reference="1 K"),
        TransferFunction().gaussian("t", center=1, sigma="1 K", color="red"),
        TransferFunction().gaussian("t", center="1 K", sigma=1, log=True, color="red"),
    ],
)
def test_positive_quantities_remain_positive_after_conversion(tf):
    with pytest.raises(ValueError, match="positive"):
        tf.compose({"t": SimArray([1.0], "-1 K")}, np.ones(1), np.arange(2))


@pytest.mark.parametrize(
    "tf",
    [
        TransferFunction().opacity("x", reference=0.1),
        TransferFunction().constant(color="red", weight_field="x", reference=0.1),
    ],
)
def test_overflow_in_finite_layer_inputs_raises(tf):
    with pytest.raises(ValueError, match="finite"):
        tf.compose({"x": SimArray([1e308], "1")}, np.ones(1), np.arange(2))


def test_optical_depth_overflow_cannot_silently_absorb_the_source():
    tf = TransferFunction().constant(color="red").opacity("x", reference=1)
    with pytest.raises(ValueError, match="finite"):
        tf.compose({"x": SimArray([1e308], "1")}, np.array([2.0]), np.arange(2))
