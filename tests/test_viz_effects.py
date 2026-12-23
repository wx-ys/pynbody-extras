"""Preview-only effects preserve detector coordinates, units and input values."""

import subprocess
import sys

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.viz import _gpu
from pynbodyext.viz.effects import hdr_rgb, particle_preview, surface_rgb


def camera():
    return viz.Camera((1, 2, 3), (1, 0, 0), (8, 3), 2, (4, 3), north=(0, 0, 1))


def particles(cam):
    # Include the left, lower and near edges, exclude the right, upper and far edges.
    xyz = [[-4, -1.5, -1], [-3, -1, 0], [3, 1, 0], [4, 0, 0], [0, 1.5, 0], [0, 0, 1]]
    return cam.center + np.asarray(xyz) @ np.stack((cam.horizontal, cam.vertical, cam.normal))


def frame():
    values = np.array([[[8, 2, 1], [np.nan, -2, np.inf]]])
    cam = viz.Camera((0, 0, 0), (0, 0, 1), 2, 1, (2, 1))
    return viz.RenderResult(cam, values, np.ones((1, 2)), np.ones((1, 2)))


def test_numpy_does_not_load_gpu():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pynbodyext.viz.effects import surface_rgb
from pynbodyext.viz import ImageData
surface_rgb(ImageData([[1, 2]]))
assert 'wgpu' not in sys.modules
assert 'matplotlib.pyplot' not in sys.modules
""",
        ],
        check=True,
    )


def test_particle_density_clips_and_converts_units():
    cam = camera()
    pos = SimArray(particles(cam) * 1000, "pc")
    mass = SimArray(np.arange(1, 7), "2 Msol")
    before = pos.copy()
    result = particle_preview(cam, pos, mass)
    expected = np.zeros((3, 4))
    expected[0, 0] = expected[2, 3] = 3
    np.testing.assert_allclose(result, expected)
    np.testing.assert_array_equal(pos, before)
    np.testing.assert_array_equal(particle_preview(cam, np.empty((0, 3)), []), 0)


@pytest.mark.parametrize(
    ("pos", "mass"),
    [
        ([1, 2, 3], [1]),
        ([[1, 2, 3]], [[1]]),
        ([[1, 2, 3]], [-0.1]),
        ([[1, 2, 3]], [np.inf]),
        ([[1, 2, 3]], np.ma.array([1], mask=True)),
        ([[1, 2, 3]], [True]),
        ([[1, 2, 3]], [1, 2]),
        ([[1, 2, np.nan]], [1]),
    ],
)
def test_invalid_particles(pos, mass):
    with pytest.raises(ValueError):
        particle_preview(camera(), pos, mass)


def test_particle_preview_requires_orthographic_geometry():
    cam = viz.Camera.panorama([0, 0, 0], [0, 0, 1], 3, (6, 3))
    with pytest.raises(ValueError, match="orthographic"):
        particle_preview(cam, [[0, 0, 1]], [1])


def test_projected_sph_matches_pynbody_samples_and_includes_nearby_centers():
    from pynbody.sph.kernels import CubicSplineKernel

    cam = camera()
    xyz = np.array([[-4.25, 0, 0], [3, 1, 0], [-3, 1, 1], [-5.05, 0, 0]])
    pos = cam.center + xyz @ np.stack((cam.horizontal, cam.vertical, cam.normal))
    smooth = SimArray([1100, 640, 2600, 440], "pc")
    mass = [4, 2, 100, 100]
    expected = np.zeros((3, 4))
    y, x = np.mgrid[-1:2, -3:4:2]
    table = CubicSplineKernel().projection().get_samples()
    for index in (0, 1):
        h = float(smooth[index]) / 1000
        radius2 = ((x - xyz[index, 0]) ** 2 + (y - xyz[index, 1]) ** 2) / h**2
        for row, col in zip(*np.where(radius2 < 4), strict=True):
            expected[row, col] += mass[index] * float(table[int(radius2[row, col] * len(table) / 4)]) / h**2
    assert expected[1, 0] > 0 and expected[0, 1] == 0
    actual = particle_preview(cam, pos, mass, smooth=smooth)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    np.testing.assert_allclose(
        particle_preview(cam, pos[:1], mass[:1], smooth="1100 pc"), particle_preview(cam, pos[:1], mass[:1], smooth=1.1)
    )


@pytest.mark.parametrize("bad", [0, -1, np.inf, [1, 2], np.ma.array([1.0], mask=True)])
def test_invalid_particle_smoothing(bad):
    with pytest.raises(ValueError):
        particle_preview(camera(), [[1, 2, 3]], [1], smooth=bad)


def test_sph_numpy_agrees_with_the_scientific_bin_sampler():
    import pynbody

    from pynbodyext.calculate import Bin1D

    rng = np.random.default_rng(819)
    sim = pynbody.new(gas=120)
    sim["pos"] = SimArray(rng.uniform([-0.3, -0.3, -0.2], [3.3, 2.3, 0.2], size=(120, 3)), "kpc")
    sim["mass"] = SimArray(rng.uniform(1, 2, size=120), "Msol")
    sim["smooth"] = SimArray(rng.uniform(0.09, 0.4, size=120), "kpc")
    bins = (Bin1D("y", 0, 2, 19) @ Bin1D("x", 0, 3, 31))(sim)
    ref = bins.sph_render(wrap=False)["mass.sum.density"]
    cam = viz.Camera((1.5, 1, 0), (0, 0, 1), (3, 2), 2, (31, 19), north=(0, 1, 0))
    image = particle_preview(cam, sim["pos"], sim["mass"], smooth=sim["smooth"])
    np.testing.assert_allclose(image, np.asarray(ref.in_units("Msol kpc^-2")), rtol=2e-13)


def test_particle_projection_bounded_work_and_tiny_samples(monkeypatch):
    from pynbodyext.viz import _preview_sph

    cam = camera()
    pos = particles(cam)
    values = np.arange(len(pos)) + 1
    expected = particle_preview(cam, pos, values, smooth=5)
    monkeypatch.setattr(_preview_sph, "_PAIR_BUDGET", 12)
    np.testing.assert_allclose(particle_preview(cam, pos, values, smooth=5), expected)
    np.testing.assert_array_equal(particle_preview(cam, [cam.center], [1], smooth=0.01), 0)
    np.testing.assert_array_equal(particle_preview(cam, [cam.center], [1], smooth=1e50) > 0, True)


def tilted_plane():
    # Nonuniform centres in kpc. Depth increases to the right and decreases upwards.
    x = np.array([0, 2, 6, 14])
    y = np.array([0, 1, 5])
    z = 20 + (x[:-1] + x[1:]) - (y[:-1] + y[1:])[:, None] * 1.5
    return viz.ImageData(z * 1000, x_edges=x * 1000, y_edges=y, x_units="pc", y_units="kpc", units="pc")


def test_surface_respects_physical_axes_and_rgb_materials():
    depth = tilted_plane()
    color = np.arange(18).reshape(2, 3, 3) / 18
    rgb = surface_rgb(depth, color=color, light=(2, -3, 1), ambient=0)
    np.testing.assert_allclose(rgb, color)
    np.testing.assert_allclose(surface_rgb(depth, light=(-2, 3, -1), ambient=0.125), 0.125)
    np.testing.assert_allclose(surface_rgb(depth, light=(0, 0, 1), ambient=0, exaggeration=0), 1)
    np.testing.assert_allclose(surface_rgb(depth, light=(0, 0, 1), ambient=0), 1 / np.sqrt(14))


def test_surface_never_bridges_missing_pixels_or_wraps_at_edge():
    z = np.array([[0, 1, np.nan, 10, np.inf]])
    image = viz.ImageData(z)
    rgb = surface_rgb(image, light=(1, 0, 0), ambient=0.25)
    np.testing.assert_allclose(rgb[0, :, 0], [0.25 + 0.75 / np.sqrt(2)] * 2 + [0, 0.25, 0])
    np.testing.assert_array_equal(z, [[0, 1, np.nan, 10, np.inf]])
    np.testing.assert_array_equal(surface_rgb(viz.ImageData([[np.nan]])), 0)


def test_peak_depth_and_hdr_share_measured_products():
    gas = viz.grid(np.ones((2, 3, 4)), axes=("x", "y", "z"), edges=tuple(np.arange(n) for n in (3, 4, 5)))
    cam = viz.Camera((1, 1.5, 2), (0, 0, 1), (2, 3), 4, (2, 3))
    tf = viz.TransferFunction().constant(color="red")
    obs = viz.scene(gas).observe(viz.view(cam).peak_depth().render(tf))
    before = obs.band("R").data.copy()
    colors = hdr_rgb(obs.to_frame(), white=0.25)
    rgb = surface_rgb(obs.image("values_peak_depth"), light=(0, 0, 1), color=colors)
    np.testing.assert_allclose(rgb[..., 0], before * 4)
    assert rgb[..., 0].max() > 1
    np.testing.assert_array_equal(obs.band("R").data, before)


def test_hdr_preserves_highlights_without_mutating_the_frame():
    source = frame()
    dtype = source.rgb.dtype
    before = source.rgb.copy()
    np.testing.assert_array_equal(hdr_rgb(source, white=2), [[[4, 1, 0.5], [0, 0, 0]]])
    np.testing.assert_array_equal(source.rgb, before)
    assert source.rgb.dtype == dtype


@pytest.mark.parametrize("white", [True, -1, 0, np.inf, np.nan])
def test_invalid_white_point(white):
    with pytest.raises(ValueError, match="white"):
        hdr_rgb(frame(), white=white)


@pytest.mark.parametrize(
    "bad",
    [
        {"ambient": 1.1},
        {"exaggeration": -1},
        {"light": (0, 0, 0)},
        {"light": [1, 0]},
        {"color": np.ones((2, 3))},
        {"color": (0, 1, -1)},
        {"backend": "unknown"},
    ],
)
def test_bad_surface_settings(bad):
    with pytest.raises(ValueError):
        surface_rgb(tilted_plane(), **bad)


def test_surface_rejects_incompatible_units():
    image = viz.ImageData([[1]], extent=(0, 1, 0, 1), x_units="rad", y_units="rad", units="kpc")
    with pytest.raises(ValueError, match="units"):
        surface_rgb(image)


def test_unavailable_device_explicit_fallback(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("adapter unavailable")

    monkeypatch.setattr(_gpu, "compute", unavailable)
    with pytest.raises(RuntimeError, match="adapter unavailable"):
        hdr_rgb(frame(), backend="gpu")
    with pytest.warns(RuntimeWarning, match="adapter unavailable"):
        np.testing.assert_array_equal(hdr_rgb(frame(), backend="auto"), hdr_rgb(frame()))


def test_missing_optional_dependency_and_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "wgpu", None)
    cam = camera()
    points, values = particles(cam), np.arange(6)
    for smooth in (None, 1.5):
        with pytest.raises(RuntimeError, match="gpu extra"):
            particle_preview(cam, points, values, smooth=smooth, backend="gpu")
        with pytest.warns(RuntimeWarning, match="gpu extra"):
            actual = particle_preview(cam, points, values, smooth=smooth, backend="auto")
        np.testing.assert_array_equal(actual, particle_preview(cam, points, values, smooth=smooth))
    with pytest.warns(RuntimeWarning, match="gpu extra"):
        np.testing.assert_allclose(surface_rgb(tilted_plane(), backend="auto"), surface_rgb(tilted_plane()))


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("wgpu")
    from wgpu.utils import get_default_device

    try:
        return get_default_device()
    except RuntimeError as exc:
        pytest.skip(f"No WebGPU adapter: {exc}")


@pytest.mark.parametrize("resolution", [(33, 31), (34, 32)])
def test_gpu_resolves_narrow_kernels_near_pixel_centres(device, resolution):
    nx, ny = resolution
    cam = viz.Camera((0, 0, 0), (0, 0, 1), (8, 6), 1, resolution)
    h = 1e-8
    ix, iy = np.array([nx // 2, 0, nx - 1]), np.array([ny // 2, ny - 1, 0])
    x = (ix + 0.5 - nx / 2) * 8 / nx
    y = (iy + 0.5 - ny / 2) * 6 / ny
    # Off-centre sources must retain the fractional offset within the kernel.
    pos = np.column_stack((x + h * np.array([0, 0.65, -1.4]), y, np.zeros(3)))
    mass = [1e-3] * len(pos)
    expected = particle_preview(cam, pos, mass, smooth=h)
    assert expected[iy[0], ix[0]] == pytest.approx(4.774648249149e12)
    assert expected[iy[0], ix[0]] > expected[iy[1], ix[1]] > expected[iy[2], ix[2]] > 0
    actual = particle_preview(cam, pos, mass, smooth=h, backend="gpu")
    np.testing.assert_allclose(actual, expected, rtol=2e-6)


def test_sph_underflow_is_explicit_on_device(device):
    cam = viz.Camera((0, 0, 0), (0, 0, 1), 3, 1, 3)
    args = cam, [[0, 0, 0]], [1e-80]
    with pytest.raises(RuntimeError, match="too small for WebGPU"):
        particle_preview(*args, smooth=1e-40, backend="gpu")
    with pytest.warns(RuntimeWarning, match="too small for WebGPU"):
        actual = particle_preview(*args, smooth=1e-40, backend="auto")
    assert actual[1, 1] > 0
    np.testing.assert_array_equal(actual, particle_preview(*args, smooth=1e-40))


def test_gpu_matches_numpy_when_available(device):
    scene = frame()
    np.testing.assert_allclose(hdr_rgb(scene, white=3, backend="gpu"), hdr_rgb(scene, white=3), rtol=2e-6)
    for depth in (tilted_plane(), viz.ImageData([[0, 1, np.nan, 10, np.inf]])):
        light = (0.52, -0.2, 0.4)
        np.testing.assert_allclose(
            surface_rgb(depth, light=light, backend="gpu"), surface_rgb(depth, light=light), rtol=2e-6
        )
    cam = camera()
    pos = np.tile(particles(cam), (501, 1))
    mass = np.arange(len(pos)) % 17
    np.testing.assert_allclose(particle_preview(cam, pos, mass, backend="gpu"), particle_preview(cam, pos, mass))
    # Verify both sides of a pixel boundary after a large world-frame translation.
    near = cam.center + np.array([1e-12, -1e-12])[:, None] * cam.horizontal
    np.testing.assert_array_equal(
        particle_preview(cam, near, [2, 7], backend="gpu"), particle_preview(cam, near, [2, 7])
    )
    cam = viz.Camera((1e6, -1e6, 0), (0.5, 0.7, 1), (6, 4), 6, (73, 49))
    rng = np.random.default_rng(773)
    pos = cam.center + rng.normal(size=(500, 3))
    mass = rng.uniform(0.5, 1.5, len(pos))
    smooth = SimArray(rng.uniform(100, 350, len(pos)), "pc")
    actual = particle_preview(cam, pos, mass, smooth=smooth, backend="gpu")
    expected = particle_preview(cam, pos, mass, smooth=smooth)
    assert np.sum(np.abs(actual - expected)) < 5e-5 * expected.sum()
    np.testing.assert_allclose(actual, expected, atol=0.05 * expected.max())
