"""Shared projection geometry and ordered rendering on scalar Cartesian fields."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import ProjectionImage
from pynbodyext.properties import OffAxisProjection, grid_ray, off_axis_projection, ray_transfer


def asymmetric():
    return {
        "axes": ("z", "x", "y"),
        "edges": ([0, 1, 3], [0, 1, 2, 3], [0, 1, 2]),
        "values": SimArray(np.arange(12.0).reshape(2, 3, 2), "K"),
    }


def test_live_projection_bridge():
    grid = asymmetric()
    projection = off_axis_projection(grid, [1.5, 1, 1.5], [0, 0, 1], [3, 2], 3, (3, 2))
    image = ProjectionImage("integral").apply(projection)
    assert image.extent == (-1.5, 1.5, -1.0, 1.0)
    assert image.units.ratio("K kpc") == pytest.approx(1)
    np.testing.assert_allclose(image.data, [[12, 18, 24], [15, 21, 27]])
    assert (image.x_label, image.y_label) == projection["axes"]
    conflicting = dict(
        projection, x_axis="x", y_axis="y", x_edges=projection["edges"][0], y_edges=projection["edges"][1]
    )
    with pytest.raises(ValueError, match="conflict"):
        ProjectionImage("integral").apply(conflicting)


def test_live_projection_plan():
    import pynbody

    from pynbodyext.calculate import Bin1D, CalculatorBase
    from pynbodyext.properties import ParticleDeposit

    s = pynbody.new(gas=1)
    s["pos"] = SimArray([[0.5] * 3], "kpc")
    s["mass"] = SimArray([3.0], "Msol")
    x, y, z = (Bin1D(k, edges=[0, 1]) for k in "xyz")
    plan = OffAxisProjection(
        [0.5] * 3, [0, 0, 1], 1, 1, (2, 3), field="density", source=ParticleDeposit(x @ y @ z)
    ).image("integral")
    image = CalculatorBase.from_key(plan.signature_key)(s)
    np.testing.assert_allclose(image.data, np.full((3, 2), 3.0))


def test_render_order_matches_physical_scalar_transfer():
    from pynbodyext.imaging.volume import Camera, TransferFunction, render

    grid = asymmetric()
    grid["alpha"] = SimArray(np.full((2, 3, 2), 0.4), "kpc^-1")
    grid["j"] = SimArray(np.asarray(grid["values"]), "K kpc^-1")
    tf = (
        TransferFunction()
        .constant(color="red", weight_field="values", reference="1 K")
        .opacity("alpha", reference="1 kpc^-1")
    )
    forward, back = [Camera([1.5, 1, 1.5], [0, 0, k], [3, 2], 3, (3, 2)) for k in (1, -1)]
    first = render(grid, forward, tf, batch_size=1)
    second = render(grid, back, tf)
    assert first.rgb.shape == (2, 3, 3)
    np.testing.assert_allclose(first.transmittance, np.exp(-1.2))
    np.testing.assert_allclose(first.coverage, 1)
    np.testing.assert_allclose(first.rgb[..., 1:], 0)
    assert np.all(first.rgb[:, :, 0] < second.rgb[:, ::-1, 0])
    for row in range(2):
        for col in range(3):
            a, b = [col + 0.5, row + 0.5, 0], [col + 0.5, row + 0.5, 3]
            exact = ray_transfer(grid, b, a, emissivity_field="j", opacity_field="alpha")
            np.testing.assert_allclose(first.rgb[row, col, 0], exact["intensity"])
    np.testing.assert_allclose(render(grid, forward, tf).rgb, first.rgb)
    assert first.to_rgb().shape == first.rgb.shape
    assert np.all((first.to_rgb() >= 0) & (first.to_rgb() <= 1))


@pytest.mark.parametrize("periodic", [False, True])
def test_perspective_agrees_with_scalar_rays(periodic):
    from pynbodyext.imaging.volume import Camera, TransferFunction, render
    from pynbodyext.util.rays import project_grid

    grid = asymmetric()
    grid["periodic"] = periodic
    grid["values"][0, 0, 0] = np.nan
    cam = Camera.perspective([1.5, 1, -1], [0.0, 0.0, 1.0], (120, 105), 5, (9, 6), near=0.2)
    tf = TransferFunction().constant(color=(1, 0, 0), weight_field="values", reference="1 K")
    frame = render(grid, cam, tf, batch_size=5)
    maps = project_grid(grid, cam)
    assert frame.camera is cam
    np.testing.assert_allclose(frame.coverage, maps["coverage"].T, atol=1e-14)
    np.testing.assert_allclose(frame.rgb[..., 0], np.nan_to_num(maps["integral"].T), atol=1e-14)
    np.testing.assert_allclose(frame.transmittance, 1.0)
    for idx, (a, b) in enumerate(zip(*cam.rays(), strict=True)):
        ray = grid_ray(grid, a, b)
        assert frame.rgb[idx % 6, idx // 6, 0] == pytest.approx(np.nan_to_num(float(ray["integral"])))
    with pytest.raises(ValueError):
        render(grid, cam, tf, batch_size=0)


def test_coverage_uses_actual_endpoints_at_large_world_coordinates():
    from pynbodyext.imaging.volume import Camera, TransferFunction, render
    from pynbodyext.properties import project_grid

    grid = dict(asymmetric(), periodic=True)
    camera = Camera([1.0e6] * 3, [1, 2, 3], 1.0, 1.0e-4, (3, 2))
    frame = render(grid, camera, TransferFunction().constant(color="white"))
    np.testing.assert_allclose(frame.coverage, project_grid(grid, camera)["coverage"].T, rtol=1e-13)


def test_mixed_coordinates_in_recipe_and_masked_axes():
    from pynbodyext.calculate import Bin1D
    from pynbodyext.imaging.volume import Camera, TransferFunction, render
    from pynbodyext.properties import ParticleDeposit

    camera = Camera([0, 0, 0], [0, 0, 1], 1, 1, (2, 3))
    x, y, z = (Bin1D(k, edges=[0, 1]) for k in "xyz")
    plan = OffAxisProjection(
        [SimArray(500.0, "pc"), 0, 1], [0, 0, 1], ["1 kpc", "2000 pc"], 1, (2, 3), source=ParticleDeposit(x @ y @ z)
    )
    np.testing.assert_allclose(plan.center, [0.5, 0, 1])
    np.testing.assert_allclose(plan.width, [1, 2])
    grid = asymmetric()
    grid["edges"] = (np.ma.array([0.0, 1.0, 3.0], mask=[False, True, False]), *grid["edges"][1:])
    with pytest.raises(ValueError, match="mask"):
        render(grid, camera, TransferFunction().constant(color="white"))


def test_masked_column_units_and_zero_coverage():
    from pynbodyext.imaging.volume import Camera, TransferFunction, render

    grid = asymmetric()
    grid["values"] = np.ma.array(grid["values"], mask=True)
    camera = Camera([1.5, 1, 1.5], [0, 0, 1], [3, 2], 3, (3, 2))
    tf = TransferFunction().constant(color="white", weight_field="values", reference="1 K")
    frame = render(grid, camera, tf)
    np.testing.assert_array_equal(frame.coverage, 0)
    np.testing.assert_array_equal(frame.rgb, 0)
    np.testing.assert_array_equal(frame.transmittance, 1)
    result = off_axis_projection(grid, [1.5, 1, 1.5], [0, 0, 1], [3, 2], 3, (3, 2))
    assert result["integral"].units.ratio("K kpc") == pytest.approx(1)
    result["integral"] = np.ma.array(result["integral"], mask=True)
    image = ProjectionImage("integral").apply(result)
    assert image.units.ratio("K kpc") == pytest.approx(1)
    assert np.isnan(image.data).all()
