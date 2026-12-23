"""Analytical limits for ordered rays crossing reconstructed Voronoi fields."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.imaging.volume import transfer


def diagnostics(cam):
    return (
        viz.view(cam)
        .mean("v", weight="w")
        .weight_integral("v", weight="w")
        .variance("v", weight="w")
        .std("v", weight="w")
        .minimum("v")
        .maximum("v")
        .peak_depth("v")
    )


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_clipped_affine_field_and_weight(sign, fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    gas = viz.VoronoiVolume(
        [[0, 0, 0], [0, 0, -10], [0, 0, 10]], v=SimArray([3, 2, 4], "km s^-1"), w=SimArray([1, 0, 3], "Msol kpc^-3")
    )
    mesh = gas.with_gradients(gradients={"v": [[0, 0, 4]] * 3, "w": [[0, 0, -3]] * 3})
    cam = viz.Camera((0, 0, 0), (0, 0, sign), 1, 2, (4, 3))
    # On [-1,1], v = clip(3 + 4z, 2, 4), w = clip(1 - 3z, 0, 3).
    # Split at -2/3, -1/4, 1/4 and 1/3. Integral of w*v^2 is 289/24.
    expected = {
        "v_mean": 259 / 120,
        "v_weight_integral": 5 / 2,
        "v_variance": 2279 / 14400,
        "v_std": np.sqrt(2279 / 14400),
        "v_minimum": 2,
        "v_maximum": 4,
        "v_peak_depth": 1 + sign * 5 / 8,
    }
    view = diagnostics(cam)
    tf = viz.TransferFunction().constant(color="gold").opacity("v", reference=1.0, strength=1e6)
    observed = view.render(tf).apply(mesh, batch_size=5)
    for name, mode, key, weight in view.projections:
        image = observed.image(name)
        direct = mesh.project(cam, field=key, statistic=mode, weight_field=weight)
        np.testing.assert_allclose(image.data, expected[name], rtol=1e-13)
        np.testing.assert_allclose(image.data, direct.data, rtol=1e-13)
        assert image.units == direct.units
    assert observed.image("v_variance").units.ratio("km^2 s^-2") == pytest.approx(1)
    assert observed.image("v_peak_depth").units.ratio("kpc") == pytest.approx(1)


def test_oblique_multicell_affine_statistics_and_one_walk(monkeypatch):
    sites = np.random.default_rng(221).normal(size=(95, 3))
    a = np.array([0.2, -0.3, 0.8])
    b = np.array([0.4, 0.6, -0.9])
    gas = viz.VoronoiVolume(sites, v=12 + sites @ a, w=10 + sites @ b)
    mesh = gas.with_gradients("v", "w", limit=False)
    cam = viz.Camera.perspective([0, 0, -3], [0.3, 0.1, 1], (41, 34), 5, (7, 6), near=0.5)
    start, end = cam.rays()
    half = 0.5 * (end - start)
    f = 12 + (start + half) @ a
    df = half @ a
    w = 10 + (start + half) @ b
    dw = half @ b
    # With t uniform on [-1,1], E[t] = dw/(3w) and E[t²] = 1/3 under w(t).
    variance = df**2 * (1 / 3 - (dw / (3 * w)) ** 2)
    calls = []
    trace = mesh._trace

    def counted(first, last):
        calls.append(len(first))
        return trace(first, last)

    monkeypatch.setattr(mesh, "_trace", counted)
    result = diagnostics(cam).apply(mesh, batch_size=25)
    assert calls == [25, 17]
    for name, expected in [
        ("v_mean", f + df * dw / (3 * w)),
        ("v_variance", variance),
        ("v_std", np.sqrt(variance)),
        ("v_maximum", f + df),
        ("v_minimum", f - df),
        ("v_peak_depth", np.full_like(f, 5.0)),
    ]:
        np.testing.assert_allclose(result.image(name).data, expected.reshape(7, 6).T, atol=3e-13)


def test_large_field_offset_preserves_sub_ulp_gradient_dispersion():
    gas = viz.VoronoiVolume([[0, 0, 0]], v=[1e16], w=[0.0])
    mesh = gas.with_gradients(gradients={"v": [[0, 0, 1]], "w": [[0, 0, 2]]}, limit=False)
    cam = viz.Camera([0, 0, 0.25], [0, 0, 1], 1, 1.5, 1)
    # Positive weights restrict the interval to [0,1] with density 2z.
    np.testing.assert_allclose(mesh.project(cam, field="v", statistic="variance", weight_field="w").data, 1 / 18)
    np.testing.assert_allclose(mesh.project(cam, field="v", statistic="variance").data, 1.5**2 / 12)
    np.testing.assert_allclose(mesh.project(cam, field="v", statistic="peak_depth").data, 1.5)


def test_constant_gradient_extreme_range_and_nonfinite_weight():
    gas = viz.VoronoiVolume([[0, 0, z] for z in range(3)], v=[4e307, -1.6e308, 1], w=[1, 1, np.nan])
    mesh = gas.with_gradients(gradients={"v": [[0, 0, 0]] * 3, "w": [[0, 0, 0]] * 3}, limit=False)
    cam = viz.Camera([0, 0, 1], [0, 0, 1], 1, 3, 1)
    for scene in (gas, mesh):
        with np.errstate(over="raise", invalid="raise"):
            std = scene.project(cam, field="v", statistic="std", weight_field="w")
        np.testing.assert_allclose(std.data, 1e308, rtol=1e-13)


def test_missing_cells_zero_weight_and_first_peak():
    sites = [[0, 0, z] for z in range(4)]
    values = [np.nan, 3, 3, np.inf]
    invalid = viz.VoronoiVolume(sites, v=values, w=[1, -2, 0, 4])
    with pytest.raises(ValueError, match="nonnegative"):
        diagnostics(viz.Camera([0, 0, 1.5], [0, 0, 1], 1, 4, 1)).apply(invalid)
    gas = viz.VoronoiVolume(sites, v=values, w=[1, 0, 0, 4])
    mesh = gas.with_gradients(gradients={"v": [[0, 0, 0]] * 4, "w": [[0, 0, 0]] * 4}, limit=False)
    cam = viz.Camera([0, 0, 1.5], [0, 0, 1], 1, 4, 1)
    for scene in (gas, mesh):
        result = diagnostics(cam).apply(scene)
        np.testing.assert_allclose(result.image("v_peak_depth").data, 1.5)
        np.testing.assert_allclose(result.image("v_weight_integral").data, 0)
        for name in ("v_std", "v_variance", "v_mean"):
            assert np.isnan(result.image(name).data).all()
    empty = viz.Camera([0, 0, 0], [0, 0, 1], 1, 0.5, 1)
    result = diagnostics(empty).apply(mesh)
    for name in ("v_std", "v_variance", "v_minimum", "v_maximum", "v_peak_depth"):
        assert np.isnan(result.image(name).data).all()
    with pytest.raises(ValueError, match="weight"):
        mesh.project(cam, field="v", statistic="maximum", weight_field="w")


def test_periodic_reference_and_tied_endpoint():
    gas = viz.VoronoiVolume([[0, 0, 0]], v=[1.0], boxsize=2)
    mesh = gas.with_gradients(gradients={"v": [[0, 0, 1]]}, reference_points=[[0, 0, 0.25]], limit=False)
    cam = viz.Camera([0, 0, 1], [0, 0, 1], 1, 4, 1)
    result = viz.view(cam).std("v").minimum("v").maximum("v").peak_depth("v").apply(mesh)
    np.testing.assert_allclose(result.image("v_std").data, 1 / np.sqrt(3))
    np.testing.assert_allclose(result.image("v_minimum").data, -0.25)
    np.testing.assert_allclose(result.image("v_maximum").data, 1.75)
    np.testing.assert_allclose(result.image("v_peak_depth").data, 2.0)
