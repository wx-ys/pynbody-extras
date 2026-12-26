"""Tests for ``pynbodyext.plot.image.compose`` (masking and map stitching)."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

from pynbodyext.imaging.image.smooth import normalize
from pynbodyext.plot.image.cmaps import sauron_cmap, to_rgba
from pynbodyext.plot.image.compose import (
    MapStyle,
    blend_images,
    blend_stack,
    compose_maps,
    create_map_mask,
    imshow_compose,
)


def gradient(shape: tuple[int, int] = (20, 30)) -> np.ndarray:
    """A map that increases along x, so the two halves of a split are distinct."""
    return np.tile(np.linspace(0.0, 1.0, shape[1]), (shape[0], 1))


def test_create_map_mask_returns_complementary_unit_masks() -> None:
    show = np.zeros((12, 16))

    mask1, mask2 = create_map_mask(show, line_angle=45, width=0.1)

    assert mask1.shape == mask2.shape == show.shape
    assert mask1.min() >= 0.0 and mask1.max() <= 1.0
    np.testing.assert_allclose(mask1 + mask2, 1.0)


@pytest.mark.parametrize("width", [0.0, 0.35])
def test_map_mask_keeps_pixel_coordinates_on_their_own_axes(monkeypatch, width):
    shape = (13, 31)
    meshgrid = np.meshgrid

    def check_grid(*args, **kwargs):
        coords = meshgrid(*args, **kwargs)
        assert sum(axis.size for axis in coords) <= sum(shape)
        return coords

    monkeypatch.setattr(np, "meshgrid", check_grid)
    left, right = create_map_mask(shape, line_angle=30, width=width, center=(8.0, 3.0))
    assert left.shape == right.shape == shape
    assert left[3, 8] == (0.0 if width == 0 else 0.5)
    assert left[3, 0] == 0.0 and left[3, -1] == 1.0
    np.testing.assert_array_equal(right, 1.0 - left)


def test_create_map_mask_hard_split_is_binary() -> None:
    mask1, mask2 = create_map_mask(np.zeros((8, 8)), line_angle=45, width=0.0)

    assert set(np.unique(mask1)) == {0.0, 1.0}
    np.testing.assert_allclose(mask1 + mask2, 1.0)
    assert mask1[0, 0] == 0.0  # below the diagonal
    assert mask1[-1, -1] == 1.0  # above it


def test_create_map_mask_soft_split_ramps_across_the_line() -> None:
    mask1, _ = create_map_mask(np.zeros((41, 41)), line_angle=0.0, width=0.2)

    column = mask1[20]
    transition = column[(column > 0.0) & (column < 1.0)]
    assert transition.size > 1  # a real ramp, not a step
    assert column[0] == 0.0 and column[-1] == 1.0
    assert np.all(np.diff(column) >= 0.0)


def test_create_map_mask_wider_ramp_is_smoother() -> None:
    narrow, _ = create_map_mask(np.zeros((41, 41)), line_angle=0.0, width=0.05)
    wide, _ = create_map_mask(np.zeros((41, 41)), line_angle=0.0, width=0.5)

    partial = lambda mask: int(((mask > 0.0) & (mask < 1.0)).sum())  # noqa: E731
    assert partial(wide) > partial(narrow)


def test_create_map_mask_angle_selects_the_axis() -> None:
    horizontal, _ = create_map_mask(np.zeros((10, 10)), line_angle=0.0, width=0.0)
    vertical, _ = create_map_mask(np.zeros((10, 10)), line_angle=90.0, width=0.0)

    # A zero-angle line splits along x, so every row is identical...
    np.testing.assert_allclose(horizontal, np.tile(horizontal[0], (10, 1)))
    # ...and a 90-degree one splits along y, so every column is identical.
    np.testing.assert_allclose(vertical, np.tile(vertical[:, :1], (1, 10)))
    np.testing.assert_allclose(vertical, horizontal.T)


def test_create_map_mask_accepts_rgb_arrays_and_shapes() -> None:
    rgb = np.zeros((6, 9, 3))

    from_rgb = create_map_mask(rgb)
    from_shape = create_map_mask((6, 9))

    assert from_rgb[0].shape == (6, 9)
    np.testing.assert_allclose(from_rgb[0], from_shape[0])
    np.testing.assert_allclose(from_rgb[1], from_shape[1])


def test_create_map_mask_honours_an_explicit_centre() -> None:
    mask1, _ = create_map_mask((11, 11), line_angle=0.0, width=0.0, center=(0.0, 0.0))

    np.testing.assert_allclose(mask1[:, 0], 0.0)  # the line moved from the centre to the left edge
    np.testing.assert_allclose(mask1[:, 1:], 1.0)


def test_create_map_mask_rejects_non_image_input() -> None:
    with pytest.raises(ValueError, match="2-D"):
        create_map_mask(np.zeros(5))


# ---------------------------------------------------------------------------
# blending
# ---------------------------------------------------------------------------


def test_blend_images_crossfades_by_the_mask() -> None:
    image1 = np.ones((4, 4)) * 4.0
    image2 = np.ones((4, 4)) * 8.0
    mask = np.full((4, 4), 0.25)

    blended = blend_images(image1, image2, mask)

    np.testing.assert_allclose(blended, 0.25 * 4.0 + 0.75 * 8.0)


def test_blend_images_broadcasts_the_mask_over_colour_channels() -> None:
    image1 = np.zeros((3, 3, 3))
    image2 = np.ones((3, 3, 3))
    mask = np.full((3, 3), 0.5)

    blended = blend_images(image1, image2, mask)

    assert blended.shape == (3, 3, 3)
    np.testing.assert_allclose(blended, 0.5)


def test_blend_images_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        blend_images(np.zeros((4, 4)), np.zeros((4, 5)), np.zeros((4, 4)))


def test_blend_images_validates_the_mask_before_broadcasting():
    layer = np.ones((2, 3, 4))
    with pytest.raises(ValueError, match="mask shape .* does not match the image shape"):
        blend_images(layer, layer, np.ones((2, 1)))


def test_blend_stack_weights_each_layer() -> None:
    layers = [np.full((2, 2), 4.0), np.full((2, 2), 8.0)]
    weights = [np.full((2, 2), 0.25), np.full((2, 2), 0.75)]

    stacked = blend_stack(layers, weights)

    np.testing.assert_allclose(stacked, 7.0)


def test_blend_stack_leaves_unsupported_pixels_empty() -> None:
    layers = [np.ones((2, 2)), np.ones((2, 2))]
    weights = [np.zeros((2, 2)), np.zeros((2, 2))]

    stacked = blend_stack(layers, weights)

    np.testing.assert_allclose(stacked, 0.0)


def test_blend_stack_validates_weight_shapes() -> None:
    with pytest.raises(ValueError, match="does not match"):
        blend_stack([np.zeros((2, 2))], [np.zeros((3, 3))])


# ---------------------------------------------------------------------------
# compose_maps / imshow_compose
# ---------------------------------------------------------------------------


def test_compose_maps_returns_an_rgba_image() -> None:
    composed = compose_maps(gradient(), gradient()[:, ::-1])

    assert composed.shape == (20, 30, 4)
    assert 0.0 <= composed.min() and composed.max() <= 1.0


def test_compose_maps_uses_each_cmap_on_its_own_side() -> None:
    data1 = gradient()
    data2 = gradient()

    # A zero-angle line leaves map 1 on the right and map 2 on the left.
    composed = compose_maps(
        data1,
        data2,
        style1=MapStyle(cmap="viridis", vmin=0.0, vmax=1.0),
        style2=MapStyle(cmap="magma", vmin=0.0, vmax=1.0),
        line_angle=0.0,
        width=0.0,
    )

    left = to_rgba(data1, "viridis", vmin=0.0, vmax=1.0)[..., :3]
    right = to_rgba(data2, "magma", vmin=0.0, vmax=1.0)[..., :3]
    np.testing.assert_allclose(composed[:, -1, :3], left[:, -1])
    np.testing.assert_allclose(composed[:, 0, :3], right[:, 0])
    assert not np.allclose(composed[:, 0], composed[:, -1])


def test_compose_maps_crossfades_in_the_transition_band() -> None:
    data1 = np.ones((21, 21))
    data2 = np.zeros((21, 21))

    composed = compose_maps(
        data1,
        data2,
        style1=MapStyle(cmap="gray", vmin=0.0, vmax=1.0),
        style2=MapStyle(cmap="gray", vmin=0.0, vmax=1.0),
        line_angle=180.0,  # map 1 (white) on the left, map 2 (black) on the right
        width=0.4,
    )

    centremost = composed[10, 10, 0]
    assert composed[10, 0, 0] > centremost > composed[10, -1, 0]


def test_opaque_crossfade_preserves_coverage_and_linear_colour() -> None:
    gray = MapStyle(cmap="gray", vmin=0.0, vmax=1.0)
    white = np.ones((1, 3))
    result = compose_maps(white, 1 - white, style1=gray, style2=gray, mask=[[0, 0.5, 1]])

    np.testing.assert_allclose(result[0], [[0, 0, 0, 1], [0.5, 0.5, 0.5, 1], [1, 1, 1, 1]])


def test_crossfade_of_identical_maps_has_no_seam() -> None:
    data = gradient()
    style = MapStyle(cmap="viridis")
    result = compose_maps(data, data, style1=style, style2=style, width=0.4)
    np.testing.assert_allclose(result, style.to_rgba(data))


def test_crossfade_commutes_with_swapping_maps_and_complementing_weights() -> None:
    first = gradient((2, 3))
    second = first[:, ::-1]
    weights = np.array([[0, 0.25, 1], [0.75, 0.5, 0.125]])

    result = compose_maps(first, second, style1="viridis", style2="magma", mask=weights)
    swapped = compose_maps(second, first, style1="magma", style2="viridis", mask=1 - weights)
    np.testing.assert_allclose(result, swapped)


def test_crossfade_interpolates_premultiplied_colours() -> None:
    from matplotlib.colors import ListedColormap

    red = MapStyle(cmap=ListedColormap([(1, 0, 0, 0.5)]))
    blue = MapStyle(cmap=ListedColormap([(0, 0, 1, 0.25)]))
    result = compose_maps([[1]], [[1]], style1=red, style2=blue, mask=[[0.25]])

    # Red covers 1/8 and blue 3/16 of the pixel. Return straight RGB for display.
    np.testing.assert_allclose(result[0, 0], [0.4, 0, 0.6, 5 / 16])


def test_crossfade_missing_pixels_contribute_no_colour_or_coverage() -> None:
    gray = MapStyle(cmap="gray", vmin=0.0, vmax=1.0)
    first = [[np.nan, 1, np.nan]]
    second = [[1, np.nan, np.nan]]
    result = compose_maps(first, second, style1=gray, style2=gray, mask=[[0.25, 0.25, 0.25]])
    np.testing.assert_allclose(result[0], [[1, 1, 1, 0.75], [1, 1, 1, 0.25], [0, 0, 0, 0]])


def test_compose_maps_keeps_empty_bins_transparent() -> None:
    data1 = np.full((8, 8), 0.5)
    data2 = np.full((8, 8), 0.5)
    data2[0, 0] = np.nan
    mask = np.zeros((8, 8))  # everything comes from the second map

    composed = compose_maps(data1, data2, mask=mask)

    assert composed[0, 0, 3] == 0.0
    assert composed[4, 4, 3] == 1.0


def test_compose_maps_accepts_an_explicit_mask() -> None:
    data1 = np.zeros((4, 4))
    data2 = np.ones((4, 4))
    mask = np.zeros((4, 4))

    composed = compose_maps(data1, data2, style2=MapStyle(cmap="gray", vmin=0.0, vmax=1.0), mask=mask)

    np.testing.assert_allclose(composed[..., 0], 1.0)  # only the second (white) map shows


def test_compose_maps_validates_the_mask_shape() -> None:
    with pytest.raises(ValueError, match="mask"):
        compose_maps(np.zeros((4, 4)), np.zeros((4, 4)), mask=np.zeros((2, 2)))


def test_compose_maps_defaults_to_the_sauron_cmap() -> None:
    data = gradient()

    composed = compose_maps(data, data)

    np.testing.assert_allclose(composed[..., :3], np.asarray(sauron_cmap(data))[..., :3])


def test_compose_maps_accepts_a_bare_cmap_name_as_a_style() -> None:
    data = gradient()

    from_string = compose_maps(data, data, style1="inferno", style2="inferno")
    from_style = compose_maps(data, data, style1=MapStyle(cmap="inferno"), style2=MapStyle(cmap="inferno"))

    np.testing.assert_allclose(from_string, from_style)


def test_map_style_limits_follow_percentiles() -> None:
    values = np.concatenate([np.linspace(0.0, 1.0, 100), [1000.0]]).reshape(1, -1)

    vmin, vmax = MapStyle(cmap="inferno", percentiles=(0, 99)).limits(values)

    assert vmin == 0.0
    assert vmax == pytest.approx(1.0)


def test_map_style_limits_honour_explicit_values() -> None:
    assert MapStyle(vmin=0.0, vmax=10.0).limits(np.zeros((2, 2))) == (0.0, 10.0)


def test_map_style_rejects_nonsense() -> None:
    with pytest.raises(TypeError, match="MapStyle"):
        compose_maps(np.zeros((2, 2)), np.zeros((2, 2)), style1=42)


def test_map_style_validates_the_stretch_at_construction() -> None:
    with pytest.raises(ValueError, match="stretch"):
        MapStyle(cmap="inferno", stretch="gamma")


def test_map_style_validates_the_percentile_range() -> None:
    with pytest.raises(ValueError, match="percentiles"):
        MapStyle(percentiles=(99, 1))


def test_map_style_can_carry_an_explicit_norm() -> None:
    from matplotlib.colors import LogNorm

    style = MapStyle(cmap="inferno", norm=LogNorm(1e-3, 1e2))
    values = np.array([[1e-3, 1e-1, 1e2]])

    rgba = style.to_rgba(values)

    expected = to_rgba(values, "inferno", norm=LogNorm(1e-3, 1e2))
    np.testing.assert_allclose(rgba, expected)
    assert style.norm_for(values) is style.norm
    with pytest.raises(ValueError, match="norm"):
        MapStyle(norm=LogNorm(), stretch="log")  # one scale, not two


def test_a_stretched_style_gets_a_truthful_colour_bar() -> None:
    """``stretch="log"`` must not be labelled with a linear scale."""
    from matplotlib.colors import FuncNorm

    style = MapStyle(cmap="inferno", stretch="log")
    values = np.array([[1e-3, 1.0, 1e2]])

    norm = style.norm_for(values)

    assert isinstance(norm, FuncNorm)
    # the bar's mapping is exactly the stretch the colours were drawn with
    vmin, vmax = style.limits(values)
    np.testing.assert_allclose(norm(values), normalize(values, stretch="log", vmin=vmin, vmax=vmax))
    assert isinstance(MapStyle(cmap="inferno").norm_for(values), matplotlib.colors.Normalize)


def test_imshow_compose_uses_the_style_norm_for_its_colour_bars() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    first = gradient() + 1e-3
    second = gradient() + 1e-3

    fig, ax = plt.subplots()
    try:
        imshow_compose(
            first,
            second,
            ax=ax,
            style1=MapStyle(cmap="inferno", norm=LogNorm(1e-3, 1.0)),
            style2=MapStyle(cmap="cividis", norm=LogNorm(1e-3, 1.0)),
        )

        assert len(fig.axes) == 3
        assert all(bar.get_yscale() == "log" for bar in fig.axes[1:])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_named_scale_uses_the_rendered_range_for_each_layer_and_draw(scale: str) -> None:
    import matplotlib.pyplot as plt

    from pynbodyext.plot.image import ImageData

    style = MapStyle(cmap="inferno", norm=scale)
    first = np.array([[2.0, 5.0], [8.0, 50.0]])
    second = first * 100.0
    for left, right in [(first, second), (second, first)]:
        expected = compose_maps(left, right, style1=style, style2=style)
        fig, ax = plt.subplots()
        try:
            artist = ImageData(left).process.compose.imshow(right, ax=ax, style=style, other_style=style)
            np.testing.assert_array_equal(artist.get_array(), expected)
            assert len(fig.axes) == 3
            for bar, data in zip(fig.axes[1:], (left, right), strict=True):
                assert bar.get_yscale() == scale
                assert bar.get_ylim() == pytest.approx((data.min(), data.max()))
            assert style.norm == scale
        finally:
            plt.close(fig)


def test_compose_keeps_explicit_norm_identity_and_bounds() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    norm = LogNorm(vmin=1.0)
    style = MapStyle(norm=norm)
    data = np.array([[2.0, 5.0], [8.0, 50.0]])
    fig, ax = plt.subplots()
    try:
        artist = imshow_compose(data, data, ax=ax, style1=style, style2=style)
        assert style.norm is norm
        assert norm.vmax == data.max()
        np.testing.assert_array_equal(artist.get_array(), compose_maps(data, data, style1=style, style2=style))
        assert len(fig.axes) == 3
        for bar in fig.axes[1:]:
            assert bar.get_ylim() == pytest.approx((1.0, 50.0))
    finally:
        plt.close(fig)


def test_image_data_can_compose_with_another_image() -> None:
    from pynbodyext.plot.image import ImageData

    first = ImageData(gradient(), extent=(0, 30, 0, 20), label="gas")
    second = ImageData(gradient()[:, ::-1], extent=(0, 30, 0, 20), label="dm")

    composed = first.process.compose(second, style=MapStyle(cmap="inferno"), other_style=MapStyle(cmap="cividis"))

    assert composed.shape == (20, 30, 4)
    np.testing.assert_allclose(composed, compose_maps(first.data, second.data, style1="inferno", style2="cividis"))
    masks = first.process.compose.masks(line_angle=0.0, width=0.0)
    assert masks[0].shape == first.shape


def test_image_data_compose_rejects_a_mismatched_other_map() -> None:
    from pynbodyext.plot.image import ImageData

    with pytest.raises(ValueError, match="shape"):
        ImageData(np.zeros((4, 4))).process.compose(np.zeros((5, 5)))


def test_imshow_compose_draws_the_image_and_two_colorbars() -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        artist = imshow_compose(
            gradient(),
            gradient()[:, ::-1],
            ax=ax,
            extent=(0.0, 30.0, 0.0, 20.0),
            label1="gas density",
            label2="dark matter density",
        )
        assert tuple(artist.get_extent()) == (0.0, 30.0, 0.0, 20.0)
        assert len(fig.axes) == 3  # the map plus one colour bar per map
    finally:
        plt.close(fig)


def test_imshow_compose_can_skip_the_colorbars() -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        imshow_compose(gradient(), gradient(), ax=ax, colorbars=False)
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)
