"""Check forward pathline scatter and temporal feedback independently of plotting."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.image.uflic import unsteady_line_integral_convolution as uflic


def test_accelerating_motion_scatter_and_nonperiodic_boundaries():
    # u=2t, x=t^2. Two substeps cover 1/4 and 3/4 px. The two segment
    # centres at 1/8 and 5/8 get equal weights after linear age decay.
    x = np.ones((4, 8))
    a, b = uflic([0 * x, 2 * x], [0 * x, 0 * x], times=[0, 1], lifetime=1, step=1, seed=12)
    t = np.random.default_rng(12).random(x.shape)
    np.testing.assert_array_equal(a.data, t)
    np.testing.assert_allclose(b.data[:, 1:-1], 0.625 * t[:, 1:-1] + 0.375 * t[:, :-2])
    np.testing.assert_allclose(b.data[:, 0], t[:, 0])
    np.testing.assert_allclose(b.data[:, -1], t[:, -2])
    assert b.ops[-1].name == "unsteady_line_integral_convolution"
    assert b.ops[-1].params["substeps"] == 2
    assert b.units is None


def test_two_generations_and_feedback():
    x = np.ones((4, 8))

    def run(**kw):
        return uflic([x] * 3, [0 * x] * 3, times=[2, 3, 4], lifetime=2, step=1, **kw)

    a, b, c = (f.data for f in run(sharpen=0, jitter=0))
    new = (b[:, 1:-1] + b[:, 2:]) / 2
    old = (a[:, :-2] + a[:, 1:-1]) / 2
    np.testing.assert_allclose(c[:, 2:-1], (0.75 * new + 0.25 * old)[:, :-1])
    first, second, third = run()
    np.testing.assert_array_equal(first.data, a)
    np.testing.assert_array_equal(second.data, b)
    assert not np.allclose(third.data, c)
    np.testing.assert_array_equal(third.data, run()[-1].data)
    assert 0 <= third.data.min() < third.data.max() <= 1


def test_velocity_reversal_does_not_erase_the_path():
    # u(t) = 1 - 2t returns to the initial position after one time unit.
    # Both half-intervals traverse the same quarter pixel in opposite directions.
    u = np.ones((3, 7))
    a, b = uflic([u, -u], [0 * u, 0 * u], times=[0, 1], step=1)
    np.testing.assert_allclose(b.data[:, 1:-1], 0.875 * a.data[:, 1:-1] + 0.125 * a.data[:, :-2])


def test_registered_physical_velocity_and_changing_times():
    x = np.ones((5, 10))
    a = ImageData(x, extent=(20, 0, 0, 5), x_units="kpc", y_units="kpc", units="kpc Myr^-1")
    b = ImageData(1000 * x, extent=(20000, 0, 0, 5000), x_units="pc", y_units="pc", units="pc Myr^-1")
    physical = uflic([a, b, a], [b, a, b], times=[0, 1, 2.5])
    raw = uflic([-0.5 * x] * 3, [x] * 3, times=[0, 1, 2.5])
    for f, ref in zip(physical, raw, strict=True):
        np.testing.assert_allclose(f.data, ref.data)
    assert physical[1].extent == b.extent
    assert physical[2].ops[-1].params["time"] == 2.5
    assert not a.ops and not b.ops
    for invalid in (a.with_data(x, units="K"), a.with_data(x, units=None), ImageData(x)):
        with pytest.raises(ValueError):
            uflic([a, invalid], [a, invalid], times=[0, 1])
    shifted = ImageData(x, extent=(21, 1, 0, 5), x_units="kpc", y_units="kpc", units="km s^-1")
    with pytest.raises(ValueError, match="edges"):
        uflic([a, shifted], [a, shifted], times=[0, 1])


def test_physical_times_convert_to_myr_without_changing_pixel_rates():
    x = np.ones((3, 5))
    u = ImageData(x, extent=(0, 5, 0, 3), x_units="kpc", y_units="kpc", units="kpc Myr^-1")
    v = u.with_data(0 * x)
    times = SimArray([0, 0.001], "Gyr")
    physical = uflic([u, u], [v, v], times=times, step=1)[1]
    expected = uflic([u, u], [v, v], times=[0, 1], step=1)[1]
    np.testing.assert_allclose(physical.data, expected.data)
    np.testing.assert_allclose(physical.ops[-1].params["times"], [0, 1])
    np.testing.assert_array_equal(times, [0, 0.001])
    # Raw velocities are in pixels per supplied time unit.
    raw = uflic([x, x], [0 * x, 0 * x], times=times, step=1)[1]
    numeric = uflic([x, x], [0 * x, 0 * x], times=[0, 0.001], step=1)[1]
    np.testing.assert_array_equal(raw.data, numeric.data)


@pytest.mark.parametrize("times", [SimArray([0, 1], "K"), np.ma.array([0, 1], mask=[False, True])])
def test_reject_invalid_physical_time_vector(times):
    u = ImageData(np.ones((3, 5)), extent=(0, 5, 0, 3), x_units="kpc", y_units="kpc", units="km s^-1")
    with pytest.raises(ValueError):
        uflic([u, u], [u, u], times=times)


def test_per_frame_masks_keep_registration_and_missing_values():
    x = np.ones((3, 5))
    u = ImageData(x, extent=(0, 5, 0, 3), x_units="kpc", y_units="kpc", units="km s^-1")
    shifted = ImageData(x, extent=(1, 6, 0, 3), x_units="kpc", y_units="kpc")
    mask = u.with_data(x > 0, units=None)
    with pytest.raises(ValueError, match="edges"):
        uflic([u, u], [u, u], times=[0, 1], mask=[mask, shifted])
    moving = np.ma.ones((2, 3, 5), dtype=bool)
    moving[1, 0, 2] = np.ma.masked
    first, second = uflic([u, u], [u, u], times=[0, 1], mask=moving)
    assert np.isfinite(first.data).all()
    np.testing.assert_array_equal(np.isnan(second.data), moving.mask[1])


def test_per_frame_bin_masks_keep_axis_order():
    import pynbody

    from pynbodyext.calculate import Bin1D

    sim = pynbody.new(gas=9)
    x, y = np.indices((3, 3)).reshape(2, -1)
    sim["pos"] = SimArray(np.column_stack((x + 0.5, y + 0.5, x * 0)), "kpc")
    sim["vel"] = SimArray(np.ones((9, 3)), "km s^-1")
    grid = (Bin1D("x", 0, 3, 3) @ Bin1D("y", 0, 3, 3))(sim)
    masks = [grid["x.mean"] > 1, grid["y.mean"] > 1]
    frames = uflic([grid["vx.mean"]] * 2, [grid["vy.mean"]] * 2, times=[0, 1], mask=masks)
    for frame, mask in zip(frames, masks, strict=True):
        np.testing.assert_array_equal(np.isfinite(frame.data), mask.grid.T)


def test_masks_and_stagnation():
    x = np.ones((4, 12))
    mask = np.ones((3, *x.shape), dtype=bool)
    mask[:, :, 5] = False
    mask[1, 0, 3] = False
    still = uflic([0 * x] * 3, [0 * x] * 3, times=[0, 1, 2], mask=mask)
    for frame, m in zip(still, mask, strict=True):
        np.testing.assert_array_equal(np.isfinite(frame.data), m)
    np.testing.assert_array_equal(still[0].data[1:], still[2].data[1:])
    u = x * 7
    other = u.copy()
    other[:, :5] *= -1
    for field in (u, other):
        a, b, c = uflic([field] * 3, [0 * x] * 3, times=[0, 1, 2], mask=mask[0])
        assert np.isnan(c.data[:, 5]).all()
        # Fast advection cannot jump a masked column.
        np.testing.assert_allclose(a.data[:, 6], b.data[:, 6])
        assert c.ops[-1].params["substeps"] >= 7
    g = np.zeros_like(x)
    g[0, 0] = np.nan
    assert np.isnan(uflic([x, x], [x, g], times=[1, 2])[-1].data[0, 0])


@pytest.mark.parametrize(
    "args",
    [
        {"seed": True},
        {"seed": -1},
        {"times": [0]},
        {"times": [1, 1]},
        {"times": [0, np.nan]},
        {"times": [1, 0]},
        {"times": [[1, 2]]},
        {"times": [False, True]},
        {"lifetime": 0},
        {"lifetime": 1.5},
        {"step": 1.1},
        {"step": 0},
        {"jitter": -1},
        {"sharpen": -1},
        {"sharpen": np.inf},
        {"jitter": 1.5},
        {"mask": np.ones((3, 2, 3))},
    ],
)
def test_reject_invalid_inputs(args):
    x = np.ones((2, 3))
    with pytest.raises(ValueError):
        uflic([x, x], [x, x], **({"times": [0, 1]} | args))
