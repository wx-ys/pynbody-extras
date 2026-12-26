"""Regional HDF5 reads, transfer responses and adaptive camera observations."""

import h5py
import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.properties import LeafGrid, leaf_ray


def test_camera_geometry_matches_across_maps_slices_and_tiled_bands(tmp_path):
    grid = viz.grid(np.arange(24.0).reshape(4, 3, 2), edges=(np.arange(5), np.arange(4), np.arange(3)), units="K")
    camera = viz.Camera.perspective((2, 1.5, -1), (0, 0, 1), (45, 30), 4, (5, 3))
    transfer = viz.TransferFunction().constant(color="red")
    request = viz.view(camera).mean(name="T").render(transfer, bands=("i", "r", "g"))
    direct = request.apply(grid, batch_size=np.int64(2))
    path = tmp_path / "bands.h5"
    viz.write_tiles(path, grid, request, tile_shape=(2, 3))
    restored = viz.read_tiles(path)
    assert restored.geometry == direct.geometry == "cartesian"
    assert restored.projections == direct.projections and restored.transfer == direct.transfer
    np.testing.assert_allclose(restored.image("T").data, direct.image("T").data)
    np.testing.assert_allclose(restored.to_frame().rgb, direct.to_frame().rgb)
    plane = viz.mesh_slice(grid, camera, field="values").image
    for image in (restored.image("T"), viz.image(restored, key="i"), plane):
        assert image.shape == (3, 5)
        assert (image.x_label, image.y_label) == camera.axes
        assert (image.x_units, image.y_units) == tuple(edge.units for edge in camera.edges)
        np.testing.assert_array_equal(image.x_edges, camera.edges[0])
        np.testing.assert_array_equal(image.y_edges, camera.edges[1])
    assert plane.units == restored.image("T").units
    assert restored.image("T").label == "mean"
    assert restored.band("i").label == "i" and restored.band("i").units is None


def test_tile_window_reads_only_requested_pixels(tmp_path, monkeypatch):
    data = viz.grid(
        {"rho": np.arange(24.0).reshape(4, 3, 2), "T": np.ones((4, 3, 2))},
        edges=(np.arange(5), np.arange(4), np.arange(3)),
        units={"rho": "Msol kpc^-3"},
    )
    camera = viz.Camera((2, 1.5, 1), (0, 0, 1), (4, 3), 2, (9, 7))
    view = (
        viz.view(camera)
        .integral("rho", name="gas/mass")
        .mean("T")
        .render(viz.TransferFunction().constant(color="orange"))
    )
    ref = view.apply(data)
    path = tmp_path / "tiles.h5"
    pin = viz.write_tiles(path, data, view, tile_shape=(2, 3)).as_ref()
    log = []
    original = h5py.Dataset.__getitem__

    def record(ds, key):
        log.append((ds.name, key))
        return original(ds, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    region = (slice(1, -1), slice(2, 8))
    cut = viz.read_tiles(path, fields=["gas/mass"], region=region)
    assert isinstance(cut, viz.TileWindow)
    assert list(cut.images) == ["gas/mass"]
    assert cut.camera.to_dict() == camera.to_dict()
    assert cut.pixel(2, 1) == (4, 2)
    with pytest.raises(ValueError):
        cut.pixel(6, 2)
    m = cut.image("gas/mass")
    np.testing.assert_array_equal(m.data, ref.image("gas/mass").data[region])
    np.testing.assert_array_equal(m.x_edges, camera.edges[0][2:9])
    np.testing.assert_array_equal(m.y_edges, camera.edges[1][1:7])
    assert m.units == ref.image("gas/mass").units
    assert [(ds, key) for ds, key in log if ds != "/completed"] == [("/map_0", (slice(1, 6), slice(2, 8)))]
    small = viz.read_tiles(path, fields=["gas/mass"], region=region, level=1)
    np.testing.assert_array_equal(small.image("gas/mass").data, m.data[::2, ::2])
    assert small.pixel(2, 2) == (6, 5)
    saved = viz.HDF5Storage(tmp_path).read(pin, fields=["gas/mass"], region=region)
    np.testing.assert_array_equal(saved.image("gas/mass").data, m.data)
    band = viz.read_tiles(path, bands=["G"], region=region)
    assert not band.images
    np.testing.assert_allclose(band.band("G").data, ref.band("G").data[region])
    for bad in (
        {"region": (slice(8, 8), slice(None))},
        {"fields": "T"},
        {"fields": ["absent"]},
        {"region": (slice(None, None, -1), slice(None))},
        {"level": True},
        {"bands": ["Q"]},
    ):
        with pytest.raises((ValueError, KeyError)):
            viz.read_tiles(path, **bad)
    with h5py.File(path, "r+") as f:
        f["completed"][1, 1] = False
    with pytest.raises(ValueError, match="ncomplete"):
        viz.read_tiles(path, region=region)


def test_tile_browser_tracks_viewport_and_disconnects(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseEvent

    volume = viz.grid(np.arange(160.0).reshape(16, 10, 1), edges=(np.arange(17), np.arange(11), [0, 1]))
    camera = viz.Camera((8, 5, 0.5), (0, 0, 1), (16, 10), 1, (16, 10))
    path = tmp_path / "zoom.h5"
    viz.write_tiles(path, volume, viz.view(camera).integral(name="a"), tile_shape=(3, 4))
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        viz.TileBrowser(path, "a", ax=ax, max_side=0)
    browser = viz.TileBrowser(path, "a", ax=ax, max_side=5, cmap="plasma")
    assert browser.window.level == 2
    assert browser.window.image("a").data.shape == (3, 4)
    norm = browser.artist.norm
    pixel = ax.transData.transform((0, 0))
    event = MouseEvent("scroll_event", fig.canvas, *pixel, step=1, button="up")
    fig.canvas.callbacks.process(event.name, event)
    assert browser.window.level == 1
    ax.set_xlim(-3, 1)
    ax.set_ylim(2, -1)
    assert browser.window.level == 0
    assert browser.window.pixel(0, 0) == (5, 4)
    np.testing.assert_array_equal(browser.window.image("a").data, viz.read_tiles(path).image("a").data[4:7, 5:9])
    assert len(ax.collections) == 1 and browser.artist.norm is norm
    previous = browser.window
    browser.disconnect()
    ax.set_xlim(-8, 8)
    assert previous is browser.window
    plt.close(fig)


def test_transfer_scan_fixes_other_fields_and_uses_physical_length():
    tf = (
        viz.TransferFunction()
        .gaussian(
            "v", center="0 km s^-1", sigma="10 km s^-1", color="red", weight_field="rho", reference="2 Msol kpc^-3"
        )
        .opacity("rho", reference="4 Msol kpc^-3")
    )
    values = SimArray([-10.0, 0.0, 10.0], "km s^-1")
    scan = viz.transfer_profile(
        tf,
        "v",
        values,
        fixed={"rho": SimArray(4.0, "Msol kpc^-3")},
        length="500 pc",
        samples=SimArray([-10000.0, 0.0, 0.0, np.nan], "m s^-1"),
        weights=[1.0, 2.0, 3.0, 4.0],
        bins=2,
    )
    np.testing.assert_allclose(scan.emission[:, 0], 2 * np.exp(-np.array([0.5, 0, 0.5])))
    np.testing.assert_allclose(scan.opacity, 1)
    np.testing.assert_allclose(scan.transmittance, np.exp(-0.5))
    np.testing.assert_allclose(scan.rgb[:, 0], scan.emission[:, 0] * (1 - np.exp(-0.5)))
    assert scan.histogram.sum() == 6
    from matplotlib import pyplot as plt

    axes = scan.draw()
    try:
        assert len(axes) == 3
    finally:
        plt.close(axes[0].figure)
    with pytest.raises(ValueError):
        viz.transfer_profile(tf, "v", values)
    with pytest.raises(ValueError):
        viz.transfer_profile(tf, "v", values, fixed={"rho": 4}, length=0)


def test_transfer_histogram_independent_bins_at_high_dynamic_range():
    tf = viz.TransferFunction().opacity("rho", reference=1)
    scan = viz.transfer_profile(tf, "rho", [0, 1], samples=[-1, 0, 0.5, 1, 2], weights=[1e30, 1e20, 2, 3, 1e30], bins=2)
    np.testing.assert_array_equal(scan.histogram, [1e20, 5])


def test_transfer_rejects_nested_units_in_histogram():
    tf = viz.TransferFunction().opacity("v", reference="1 km s^-1")
    values = SimArray([0.0, 1.0, 2.0], "km s^-1")
    samples = SimArray([500.0, 1500.0], "m s^-1")
    scan = viz.transfer_profile(tf, "v", values, samples=samples, bins=2)
    np.testing.assert_array_equal(scan.histogram, [1, 1])
    with pytest.raises(ValueError, match="unit"):
        viz.transfer_profile(tf, "v", values, samples=[SimArray(500.0, "m s^-1"), SimArray(1500.0, "m s^-1")])
    with pytest.raises(ValueError, match="unit"):
        viz.transfer_profile(tf, "v", values, samples=samples, weights=[1.0, SimArray(2.0, "Msol")])


def leaves(periodic=False):
    g = pynbody.new(gas=4)
    g["pos"] = SimArray([[0.12, 0.1, 0.1], [0.35, 0.1, 0.1], [0.7, 0.1, 0.1], [1.8, 0.1, 0.1]], "kpc")
    g["mass"] = SimArray([1.0, 2.0, 3.0, 4.0], "Msol")
    return LeafGrid([0] * 3, [2] * 3, min_depth=1, max_depth=3, max_particles=1, periodic=periodic)(g)


@pytest.mark.parametrize("periodic", [True, False])
def test_adaptive_scene_shares_clipped_paths_with_linear_render(periodic, monkeypatch):
    from pynbodyext.kernels import leaf_grid

    # Count individual reference calls here. test_leaf_native checks
    # the corresponding shared traversal count for native batches.
    monkeypatch.setattr("pynbodyext.viz.leaves._native_leaf", lambda: None)
    tree = leaves(periodic)
    cam = viz.Camera((1, 0.1, 0.1), (1, 0, 0), (0.4, 0.4), 4, (3, 1), north=(0, 0, 1))
    scene = viz.scene(tree)
    tf = viz.TransferFunction().constant(color="red", strength=2)
    view = viz.view(cam).integral("density").coverage("density").render(tf)
    reference = leaf_ray(tree, [-1, 0.1, 0.1], [3, 0.1, 0.1])
    fn = leaf_grid._trace
    calls = []

    def count(*a):
        calls.append(1)
        return fn(*a)

    monkeypatch.setattr(leaf_grid, "_trace", count)
    obs = scene.observe(view, batch_size=2)
    assert len(calls) == 3
    assert obs.geometry == "leaf"
    np.testing.assert_allclose(obs.image("density").data[0, 1], reference["integral"])
    np.testing.assert_allclose(obs.image("density_coverage").data[0, 1], reference["coverage"])
    np.testing.assert_allclose(obs.band("R").data[0, 1], 8 if periodic else 4)
    np.testing.assert_allclose(scene.project(cam, field="density").data, obs.image("density").data)
    np.testing.assert_allclose(scene.render(cam, tf).rgb, obs.to_frame().rgb)
    ray = viz.ray_profile(scene, cam, pixel=(1, 0), fields=["density"])
    np.testing.assert_allclose(ray.depth, reference["depth"])
    np.testing.assert_array_equal(ray.cell_ids, reference["indices"])
    with pytest.raises(ValueError):
        scene.observe(view, batch_size=True)


def test_leaf_geometry_is_independent_of_scalar_names_and_checks_midpoints():
    tree = leaves()
    tree["edges"] = tree["density"]
    cam = viz.Camera((1, 0.1, 0.1), (1, 0, 0), (0.4, 0.4), 4, 1, north=(0, 0, 1))
    obs = viz.scene(tree).observe(viz.view(cam).peak_depth("edges").std("density"))
    ref = leaf_ray(tree, [-1, 0.1, 0.1], [3, 0.1, 0.1])
    density = np.asarray(tree["density"])[ref["indices"]]
    np.testing.assert_allclose(obs.image("edges_peak_depth").data, ref["depth"][np.argmax(density)])
    w = np.asarray(ref["length"])
    avg = np.average(density, weights=w)
    np.testing.assert_allclose(obs.image("density_std").data, np.sqrt(np.average((density - avg) ** 2, weights=w)))
    tree["node_center"][0, 0] = 1000.0
    with pytest.raises(ValueError, match="center"):
        viz.scene(tree)


def test_leaf_detector_empty_rays_and_bad_topology():
    tree = leaves()
    cam = viz.Camera((7, 7, 7), (1, 0, 0), 1, 1, 2)
    obs = viz.scene(tree).observe(viz.view(cam).mean("density").coverage("mass"))
    assert np.isnan(obs.image("density_mean").data).all()
    assert not obs.image("mass_coverage").data.any()
    tree["first_child"][0] = 0
    with pytest.raises(ValueError, match="topology"):
        viz.scene(tree)
