"""Linear bands share the image geometry, processing and diagnostics of scalar maps."""

import numpy as np
import pytest

from pynbodyext.plot.image import ImageData
from pynbodyext.imaging.volume import Camera, RenderResult


def _frame(*, perspective=False):
    if perspective:
        camera = Camera.perspective([0, 0, -2], [0, 0, 1], (70, 50), 4, (5, 3))
    else:
        camera = Camera([0, 0, 0], [0, 0, 1], (2.5, 3), 4, (5, 3))
    linear = np.arange(45.0).reshape(5, 3, 3).swapaxes(0, 1) / 10
    return RenderResult(camera, linear, np.ones((3, 5)), np.ones((3, 5)))


@pytest.mark.parametrize("perspective", [True, False])
def test_camera_channels_are_linear_in_row_column_order_and_reach_image_post(perspective):
    import pynbodyext.calculate  # noqa: F401 - enable the ImagePost view

    frame = _frame(perspective=perspective)
    obs = frame.multiband(("i", "r", "g"))
    assert obs.bands == ("i", "r", "g")
    assert frame.multiband().bands == ("R", "G", "B")
    for k, name in enumerate(obs):
        image = obs[name]
        assert isinstance(image, ImageData)
        assert image.label == name
        assert image.shape == (3, 5)
        np.testing.assert_array_equal(image.data, frame.rgb[..., k])
        assert (image.x_label, image.y_label) == frame.camera.axes
        for axis, edge in zip("xy", frame.camera.edges, strict=True):
            np.testing.assert_array_equal(getattr(image, f"{axis}_edges"), edge)
            assert getattr(image, f"{axis}_units").ratio(edge.units) == pytest.approx(1)
        assert image.post.gini() == image.gini()
    assert obs["i"].data.max() > 1
    np.testing.assert_allclose(obs.to_rgb(), np.clip(frame.rgb, 0, 1))
    np.testing.assert_allclose(obs.to_rgb(softening=0.3), frame.to_rgb(softening=0.3))


def test_per_band_effects_preserve_history_and_draw_independent_noise():
    from pynbodyext.imaging.volume import MultibandImage

    frame = _frame()
    obs = frame.multiband()
    widths = {"R": "500 pc", "G": "1 kpc", "B": "2 kpc"}
    gains = {"R": 1, "G": 0.2, "B": 2}
    processed = obs.psf(fwhm=widths).expose(gains)
    for band in obs:
        expected = obs[band].psf(fwhm=widths[band])
        np.testing.assert_allclose(processed[band].data, expected.data * gains[band])
        assert [op.name for op in processed[band].ops] == ["convolve_psf", "expose"]
        assert processed[band].extent == obs[band].extent
        assert not obs[band].ops
    sky = ImageData(np.zeros((9, 15)), units="counts")
    sky.data[2, 1] = np.nan
    blank = MultibandImage(dict.fromkeys(("u", "g", "r", "i"), sky))
    noisy = blank.noise(sigma=1, seed=42)
    reordered = MultibandImage(dict(reversed(tuple(blank.items()))))
    repeated = reordered.noise(sigma=dict.fromkeys(blank, 1), seed=42)
    for band in blank:
        np.testing.assert_array_equal(noisy[band].data, repeated[band].data)
        assert noisy[band].ops[-1].name == "add_noise"
        assert np.isnan(noisy[band].data[2, 1])
    assert not np.allclose(noisy["u"].data, noisy["g"].data, equal_nan=True)
    assert np.nanmin(noisy["g"].data) < 0
    assert noisy["g"].units == "counts"
    assert np.nanmax(sky.data) == 0


def test_unit_aware_ratio_and_colour_are_scalar_maps_with_distinct_domains():
    from pynbodyext.imaging.volume import MultibandImage

    a = ImageData(np.array([[1, -1, 0, np.nan], [2, -1, 1, np.inf]]), units="kpc", extent=(1, 5, -1, 1))
    b = a.with_data([[100, 100, 10, 1], [0, -2, np.inf, 3]], units="pc")
    obs = MultibandImage({"a": a, "b": b})
    ratio = obs.ratio("a", "b")
    color = obs.color("a", "b")
    np.testing.assert_allclose(ratio.data, [[10, -10, 0, np.nan], [np.nan, 500, np.nan, np.nan]])
    assert color.data[0, 0] == pytest.approx(-2.5)
    assert np.isnan(color.data.flat[1:]).all()
    assert color.units == "mag" and ratio.units == "1"
    assert color.extent == a.extent == ratio.extent
    large = ImageData(np.array([[1e300, 1e-300]]))
    small = large.with_data(large.data[:, ::-1])
    extreme = MultibandImage({"a": large, "b": small})
    np.testing.assert_allclose(extreme.color("a", "b").data, [[-1500, 1500]])
    with pytest.raises(ValueError, match="units"):
        MultibandImage({"a": a, "b": b.with_data(b.data, units="s")}).ratio("a", "b")


def test_display_order_and_peak_stretch_are_independent_of_measurement_data():
    from pynbodyext.imaging.volume import MultibandImage

    base = _frame().multiband()
    obs = MultibandImage({**base, "u": base["B"]}).expose(2)
    with pytest.raises(ValueError, match="three"):
        obs.to_rgb()
    rgb = obs.to_rgb(("u", "G", "R"), white=10, softening=0.4)
    linear = np.stack([obs[k].data for k in ("u", "G", "R")], axis=-1)
    peak = linear.max(axis=-1, keepdims=True)
    np.testing.assert_allclose(rgb, linear * np.arcsinh(peak / 0.4) / np.arcsinh(25) / peak)
    assert obs["G"].data.max() > 1


def test_invalid_pixels_are_dark_only_at_display_and_only_in_their_channel():
    from pynbodyext.imaging.volume import MultibandImage

    red = ImageData(np.array([[np.nan, np.inf, -0.5, 0.0]]))
    green = red.with_data(np.full(red.shape, 0.5))
    obs = MultibandImage({"R": red, "G": green, "B": green})
    rgb = obs.to_rgb(white=0.5, softening=0.2)
    np.testing.assert_array_equal(rgb[..., 0], 0)
    np.testing.assert_array_equal(rgb[..., 1:], 1)
    np.testing.assert_array_equal(obs["R"].data, [[np.nan, np.inf, -0.5, 0.0]])


@pytest.mark.parametrize("reference", [True, False])
def test_extreme_display_and_unit_scales_preserve_representable_values(monkeypatch, reference):
    from pynbodyext.imaging.volume import MultibandImage, transfer

    if reference:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    for white, softening in ((1e-320, 1.0), (1e-308, 1e300)):
        red, green, blue = (ImageData(np.array([[value]])) for value in (softening, 0.0, white / 2))
        rgb = MultibandImage({"R": red, "G": green, "B": blue}).to_rgb(white=white, softening=softening)
        np.testing.assert_allclose(rgb[0, 0], [1.0, 0.0, np.arcsinh(1.0) / 2], rtol=5e-13)
    for x, y, a_units, b_units, expected in ((1e306, 1e-3, "pc", "kpc", 1e306), (1e-307, 1e17, "kpc", "pc", 1e-321)):
        a, b = ImageData(np.array([[x]]), units=a_units), ImageData(np.array([[y]]), units=b_units)
        ratio = MultibandImage({"a": a, "b": b}).ratio("a", "b")
        np.testing.assert_allclose(ratio.data, [[expected]], rtol=5e-15, atol=0)


def test_bad_names_grids_and_parameters_fail_explicitly():
    from pynbodyext.imaging.volume import MultibandImage

    frame = _frame()
    for names in (("R", "G", "R"), ("i", "g"), (" ", "r", "g")):
        with pytest.raises(ValueError, match="band"):
            frame.multiband(names)
    obs = frame.multiband()
    ref = obs["R"]
    for other in (
        ImageData(np.ones((5, 3))),
        ref.with_data(ref.data, x_units="pc"),
        ref.with_data(ref.data, x_edges=ref.x_edges + 1, extent=None),
        ref.with_data(ref.data, conversion_context={"a": 0.2}),
    ):
        with pytest.raises(ValueError, match="grid"):
            MultibandImage({"a": ref, "b": other})
    with pytest.raises(ValueError, match="band"):
        obs.expose({"R": 1, "G": 1, "X": 2})
    for invalid in (-1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="sigma"):
            obs.noise(sigma=invalid, seed=0)
        with pytest.raises(ValueError, match="factor"):
            obs.expose(invalid)
        with pytest.raises(ValueError, match="seed"):
            obs.noise(sigma=1, seed=invalid)


def test_ordered_band_pairs_round_trip_through_portable_codec():
    from pynbodyext.calculate.store.codec import ValueCodec
    from pynbodyext.imaging.volume import MultibandImage

    obs = _frame().multiband(("i", "r", "g")).noise(sigma=0.5, seed=12)
    codec = ValueCodec(portable_only=True)
    saved = codec.encode(tuple(obs.items()))
    for restored in (MultibandImage(dict(obs)), MultibandImage(dict(codec.decode(saved)))):
        assert restored.bands == obs.bands
        np.testing.assert_array_equal(restored.to_rgb(), obs.to_rgb())
        assert restored["g"].ops == obs["g"].ops
