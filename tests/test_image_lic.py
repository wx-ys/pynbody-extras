"""Planar LIC must follow the detector geometry and respect holes in the measured field."""

import subprocess
import sys

import numpy as np
import pytest

from pynbodyext.imaging.image import ImageData, line_integral_convolution as lic


@pytest.mark.parametrize("vertical", [False, True])
def test_box_is_a_truncated_line_average(vertical):
    u = np.ones((7, 11))
    noise = np.random.default_rng(17).random(u.shape)
    expected = np.empty_like(noise)
    for y, x in np.ndindex(u.shape):
        pixels = noise[max(0, y - 2) : y + 3, x] if vertical else noise[y, max(0, x - 2) : x + 3]
        expected[y, x] = pixels.mean()
    actual = (
        lic(0 * u, u, steps=2, kernel="box", seed=17) if vertical else lic(u, 0 * u, steps=2, kernel="box", seed=17)
    )
    np.testing.assert_allclose(actual.data, expected)


def test_mask_nonfinite_and_zero_vectors_are_barriers():
    u = np.ones((4, 7))
    v = np.zeros_like(u)
    mask = np.ones_like(u, dtype=bool)
    u[0, 3], v[1, 3], u[2, 3], mask[3, 3] = np.nan, np.inf, 0, False
    before = u.copy()
    texture = lic(u, v, steps=8, mask=mask, kernel="box").data
    noise = np.random.default_rng(0).random(u.shape)
    assert np.isnan(texture[:, 3]).all()
    for cols in (slice(3), slice(4, None)):
        expected = noise[:, cols].mean(axis=1)
        np.testing.assert_allclose(texture[:, cols], np.repeat(expected[:, None], 3, axis=1))
    np.testing.assert_array_equal(u, before)
    assert np.isnan(lic(np.zeros_like(u), np.zeros_like(u)).data).all()


def test_hann_subpixel_interpolation_and_stagnation():
    ones = np.ones((1, 5))
    t = np.random.default_rng(2).random(ones.shape)[0]
    texture = lic(ones, 0 * ones, steps=1, step=0.5, seed=2)
    assert texture.data[0, 2] == pytest.approx(0.75 * t[2] + 0.125 * (t[1] + t[3]))
    # A zero interpolated at the midpoint stops the trace before it crosses.
    result = lic([[1.0, -1.0]], [[0.0, 0.0]], seed=4)
    np.testing.assert_allclose(result.data, np.random.default_rng(4).random((1, 2)))


def test_unit_conversion_signed_spacing_and_provenance():
    a = np.ones((6, 10))
    context = {"a": 0.5}
    x = ImageData(
        a,
        extent=(20, 0, 0, 12000),
        x_units="kpc",
        y_units="a pc",
        units="km s^-1",
        label="vx",
        conversion_context=context,
    )
    y = ImageData(a * 1000, extent=(20000, 0, 0, 6), x_units="pc", y_units="kpc", units="m s^-1", label="vz")
    actual = lic(x, y)
    np.testing.assert_allclose(actual.data, lic(-a, 2 * a).data)
    assert actual.extent == x.extent and actual.units is None
    assert actual.conversion_context == context and actual.y_units == x.y_units
    assert actual.ops[-1].name == "line_integral_convolution" and actual.ops[-1].params["seed"] == 0
    assert not x.ops and not y.ops


def test_rotating_field_is_reversible_and_repeatable():
    y, x = np.mgrid[-16:17, -16:17]
    image = lic(-y, x, seed=74).data
    np.testing.assert_allclose(lic(y, -x, seed=74).data, image)
    np.testing.assert_array_equal(lic(-y, x, seed=74).data, image)
    assert not np.allclose(lic(-y, x).data, image, equal_nan=True)
    assert np.isnan(image[16, 16]) and np.isnan(image).sum() == 1
    assert 0 <= np.nanmin(image) < np.nanmax(image) <= 1


def test_typed_square_fields_and_mask_preserve_bin_orientation():
    import pynbody
    from pynbodyext.calculate import Bin1D

    sim = pynbody.new(gas=16)
    x, y = np.indices((4, 4)).reshape(2, -1)
    sim["x"], sim["y"], sim["mass"] = x + 0.5, y + 0.5, x + 2.0 * y + 1
    grid = (Bin1D("x", 0, 4, 4) @ Bin1D("y", 0, 4, 4))(sim)
    f = grid["mass.sum"]
    masked = lic(f, f, mask=f > 4)
    assert masked.extent == (0, 4, 0, 4)
    np.testing.assert_array_equal(np.isnan(masked.data), (x + 2 * y + 1 <= 4).reshape(4, 4).T)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"steps": True},
        {"steps": 1.5},
        {"step": 0},
        {"step": 1.1},
        {"step": np.nan},
        {"kernel": "nonexistent"},
        {"seed": -1},
        {"seed": True},
        {"mask": np.ones((2, 3))},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises((ValueError, TypeError)):
        lic([[1, 2]], [[0, 0]], **kwargs)


def test_registration_errors():
    a = ImageData([[1, 2]], extent=(0, 2, 0, 1), units="K")
    for b in (
        a.with_data([[1, 2]], units="km s^-1"),
        ImageData([[1, 2]], extent=(1, 3, 0, 1), units="K"),
        ImageData([[1, 2]]),
        ImageData([[1], [2]]),
    ):
        with pytest.raises(ValueError):
            lic(a, b)
    uneven = ImageData([[1, 2]], x_edges=[0, 1, 3], y_edges=[0, 1])
    with pytest.raises(ValueError, match="uniform"):
        lic(uneven, uneven)
    with pytest.raises(ValueError, match="edges"):
        lic(a, a, mask=ImageData([[1, 1]], extent=(1, 3, 0, 1)))


def test_lic_does_not_import_drawing_or_calculators():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pynbodyext.imaging.image import line_integral_convolution
line_integral_convolution([[1, 1]], [[1, 1]])
assert not {"matplotlib", "pynbodyext.plot", "pynbodyext.calculate"}.intersection(sys.modules)
""",
        ],
        check=True,
    )
