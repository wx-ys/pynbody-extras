"""Support of grid samples, rays and half-open transfer functions."""

import math
from fractions import Fraction

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray as A

from pynbodyext import properties as p, viz
from pynbodyext.imaging.volume import transfer


@pytest.mark.parametrize("shift", [0.0, 0.001, 2**-52])
def test_reversed_corner_and_a_real_missing_layer(shift):
    eps = 2**-52
    xs = [-0.5 * eps, 1.0 + eps + shift, 3.0 + 4 * eps]
    left, corner, right = map(Fraction, xs)
    assert (3 * (corner - left) == right - left) == (shift == 0)
    vals = np.ones((2, 2, 1))
    vals[0, 1, 0] = vals[1, 0, 0] = np.nan
    g = {
        "edges": (xs, [0.0, 1.0, 3.0], [0.0, 1.0]),
        "axes": tuple("xyz"),
        "values": A(vals, "K"),
        "emissivity": A(vals, "K kpc^-1"),
        "opacity": A(np.ones_like(vals), "kpc^-1"),
    }
    start, end = [xs[0], 0.0, 0.5], [xs[-1], 3.0, 0.5]
    forward, reverse = p.grid_ray(g, start, end), p.grid_ray(g, end, start)
    np.testing.assert_array_equal(forward["indices"], reverse["indices"][::-1])
    np.testing.assert_allclose(forward["length"], reverse["length"][::-1], rtol=1e-11, atol=0)
    assert len(forward["indices"]) == 2 + bool(shift)
    assert min(forward["length"]) > 0
    for a, b in ((start, end), (end, start)):
        intensity = p.ray_transfer(g, a, b)["intensity"]
        if shift:
            assert np.isnan(intensity)
        else:
            distance = math.hypot(xs[-1] - xs[0], 3.0)
            assert float(intensity.in_units("K")) == pytest.approx(1 - math.exp(-distance))


@pytest.mark.parametrize(
    "value,unit,known", [(0.35, "kpc", True), (350.0, "pc", True), (350.01, "pc", False), (349.99, "pc", False)]
)
def test_only_positive_cic_weights_propagate_missing_values(value, unit, known):
    grid = {"edges": ([0.2, 0.3, 0.4, 0.5],), "values": A([np.nan, 42.0, np.nan], "K")}
    point = A([value], unit)
    actual = float(p.sample_grid(grid, point).in_units("K"))
    assert actual == 42 if known else np.isnan(actual)
    assert p.sample_grid(grid, point, method="ngp") == 42


@pytest.mark.parametrize("x,expected", [(0.6999, 2.0), (0.7, 8.0), (0.7001, 8.0)])
def test_face_ownership_and_scientific_units(x, expected):
    scene = viz.scene(
        {"rho": np.array([[[2.0]], [[8.0]]])},
        edges=(A([0, 700, 1000], "pc"), [0, 1], [0, 1]),
        units={"rho": "Msol kpc^-3"},
    )
    for center in (A([x, 0.5, 0.5], "kpc"), A([x * 1000, 500, 500], "pc")):
        camera = viz.Camera(center, [0, 0, 1], 0.1, 1, (1, 1))
        image = scene.observe(viz.view(camera).integral("rho")).image("rho")
        np.testing.assert_allclose(A(image.data, image.units).in_units("Msol kpc^-2"), expected)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "bound,unit,x",
    [
        ("100 pc", "kpc", 0.1),
        ("700 pc", "kpc", 0.7),
        ("0.7 kpc", "pc", 700.0),
        ("1000 m s^-1", "km s^-1", 1.0),
        ("1 Mpc", "kpc", 1000.0),
        ("1000 kpc", "Mpc", 1.0),
        ("1000000 pc^2", "kpc^2", 1.0),
        ("0.1 kpc", "kpc", 0.1),
    ],
)
def test_transfer_boundary_and_adjacent_floats(monkeypatch, native, bound, unit, x):
    calls = []
    if native:
        require_native()
        original = transfer._volume_kernel

        def fetch(name):
            kernel = original(name)
            if name != "volume_coefficients":
                return kernel

            def record(*args):
                result = kernel(*args)
                assert result is not None
                calls.append(name)
                return result

            return record

        monkeypatch.setattr(transfer, "_volume_kernel", fetch)
    else:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    tf = (
        viz.TransferFunction()
        .tophat("q", lower=0.0, upper=bound, color="red")
        .tophat("q", lower=bound, upper=2 * x, color="blue")
    )
    repeats = 512 if native else 1
    sample = A(np.tile([np.nextafter(x, 0.0), x, np.nextafter(x, np.inf)], repeats), unit)
    colors, _, coverage = tf.compose({"q": sample}, np.ones(len(sample)), np.arange(len(sample) + 1))
    np.testing.assert_array_equal(colors, np.tile([[1, 0, 0], [0, 0, 1], [0, 0, 1]], (repeats, 1)))
    np.testing.assert_array_equal(coverage, np.ones(len(sample)))
    assert bool(calls) == native


@pytest.mark.parametrize(
    "value,unit,red",
    [(99.9, "pc", 1.0), (0.0999, "kpc", 1.0), (100.0, "pc", 0.0), (0.1, "kpc", 0.0), (0.1001, "kpc", 0.0)],
)
def test_observation_and_direct_render_keep_scientific_map_independent(value, unit, red):
    scene = viz.scene(
        {"x": np.full((1, 1, 1), value), "rho": np.ones((1, 1, 1))},
        edges=([0, 1],) * 3,
        units={"x": unit, "rho": "Msol kpc^-3"},
    )
    camera = viz.Camera([0.5] * 3, [0, 0, 1], 1, 1, (1, 1))
    tf = viz.TransferFunction().tophat("x", lower=0.0, upper="100 pc", color="red")
    obs = scene.observe(viz.view(camera).integral("rho").render(tf))
    np.testing.assert_array_equal(obs.image("rho").data, [[1]])
    for frame in (obs.to_frame(), scene.render(camera, tf)):
        np.testing.assert_array_equal(frame.rgb.ravel(), [red, 0, 0])
