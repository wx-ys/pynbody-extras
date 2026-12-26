"""Check the orientation, intensity and support of sparse streamline textures."""

import numpy as np
import pytest

from pynbodyext.imaging.image._lic_oriented import oriented_lic


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("direction", [1, 1j])
def test_single_drop_brightens_downstream_and_reverses_with_field(direction, fast):
    # The only draw below .005 in this array is at row 3, column 15.
    field = np.full((7, 31), direction, dtype=complex)
    settings = dict(steps=3, step=1, seed=687, density=0.005, fast=fast)
    forward = oriented_lic(field, **settings)
    reverse = oriented_lic(-field, **settings)
    axis = 1 if direction == 1 else 0
    np.testing.assert_allclose(forward, np.flip(reverse, axis=axis))
    line = forward[3, 12:19] if direction == 1 else forward[:, 15]
    assert np.all(np.diff(line) > 0)
    assert 0 < line[0] < line[-1] <= 1
    if not fast:
        # A unit impulse recovers the full normalized ramp.
        np.testing.assert_allclose(line, np.arange(1, 8) / 28)
    elif direction == 1:
        # A rasterized disk covers adjacent rows with its antialiased edge.
        assert 0 < forward[4, 18] < forward[3, 18]
        assert not forward[5:].any()


def test_olic_matches_a_discrete_ramp_convolution_with_overlapping_drops():
    field = np.ones((8, 31), dtype=complex)
    drops = np.random.default_rng(28).random(field.shape) < 0.2
    ramp = np.arange(1, 10) / 45
    expected = [np.convolve(row, ramp, mode="same") for row in drops]
    actual = oriented_lic(field, 4, 1, 28, 0.2, fast=False)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("fast", [False, True])
def test_streaks_stop_at_the_gap_without_reappearing_or_wrapping(fast):
    field = np.ones((7, 31), dtype=complex)
    field[:, 18] = np.nan
    field[1, 25] = np.nan
    before = field.copy()
    out = oriented_lic(field, 28, 0.8, 687, 0.005, fast=fast)
    np.testing.assert_array_equal(np.isnan(out), ~np.isfinite(field))
    assert out[3, 17] > out[3, 14] > 0
    assert np.nanmax(out[:, 19:]) == 0
    np.testing.assert_array_equal(before, field)


@pytest.mark.parametrize("fast", [False, True])
def test_oriented_textures_are_bounded_reproducible_and_empty_without_drops(fast):
    y, x = np.mgrid[-17:18, -17:18]
    field = -y + 1j * x
    field[17, 17] = np.nan
    result = oriented_lic(field, 12, 0.75, 42, 0.02, fast=fast)
    assert 0 <= np.nanmin(result) < np.nanmax(result) <= 1
    np.testing.assert_array_equal(result, oriented_lic(field, 12, 0.75, 42, 0.02, fast=fast))
    assert not np.allclose(result, oriented_lic(-field, 12, 0.75, 42, 0.02, fast=fast), equal_nan=True)
    assert np.isnan(result[17, 17])
    empty = oriented_lic(field, 12, 0.75, 42, 1e-20, fast=fast)
    assert not np.any(empty[np.isfinite(field)])
    assert np.isnan(oriented_lic(field * np.nan, 12, 0.75, 42, 0.02, fast=fast)).all()
