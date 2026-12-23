"""Shared colours in scientific images, figures and recorded observations."""

import importlib.util
import json
import subprocess
import sys
import tomllib
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib.figure import Figure
from test_viz_explore import setup_scene

from pynbodyext import viz
from pynbodyext.plot.image import ImageData, MapStyle, cmaps, get_cmap


def test_cubehelix_matches_arepo_reference_samples_and_cut():
    # Integer indices into cubehelix_1.tbl and cubehelix_1_50.tbl at ArepoVTK 10b14c1.
    full = get_cmap("arepo_cubehelix")
    cut = get_cmap("arepo_cubehelix_50")
    assert full.N == 256 and cut.N == 206
    rgba = full(np.arange(full.N))
    np.testing.assert_array_equal(
        rgba[[0, 50, 128, 255], :3] * 255, [[0, 0, 0], [60, 73, 126], [183, 146, 99], [255, 255, 255]]
    )
    np.testing.assert_array_equal(cut(np.arange(cut.N)), rgba[50:])
    for cmap in (full, cut):
        indices = np.arange(cmap.N)
        np.testing.assert_array_equal(matplotlib.colormaps[cmap.name + "_r"](indices), cmap(indices)[::-1])
        assert cmap(np.nan)[3] == 0.0
        for suffix in ("", "_r"):
            with pytest.raises((ValueError, TypeError)):
                get_cmap(cmap.name + suffix).colors[0] = (1.0, 0.0, 0.0)


def test_plotbin_registers_first_in_a_fresh_interpreter():
    pytest.importorskip("plotbin.sauron_colormap")
    # plotbin returns early if sauron is already registered.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import matplotlib
import numpy as np
from plotbin.sauron_colormap import register_sauron_colormap
register_sauron_colormap()
x = np.arange(256)
expected = {name: matplotlib.colormaps[name](x) for name in ('sauron', 'sauron_r')}
from pynbodyext.plot.image import sauron_cmap, sauron_cmap_r
for cmap in (sauron_cmap, sauron_cmap_r):
    np.testing.assert_array_equal(cmap(x), expected[cmap.name])
""",
        ],
        check=True,
    )


def test_sources_are_discoverable_without_installing_optional_maps():
    assert {
        "sauron",
        "twilight_shifted",
        "arepo_cubehelix",
        "arepo_cubehelix_50",
        "cmyt.arbre",
        "cmyt.dusk",
        "cmyt.kelp",
        "cmyt.xray",
    } <= cmaps.CMAPS.keys()
    for name, info in cmaps.CMAPS.items():
        assert info.source and info.url.startswith("https://") and info.usage
        assert cmaps.cmap_info(name + "_r") is info
    assert "Cappellari" in cmaps.cmap_info("sauron").source
    assert "Emsellem" in cmaps.cmap_info("sauron_r").source
    assert "Green" in cmaps.cmap_info("arepo_cubehelix").source
    assert "Matplotlib" in cmaps.cmap_info("twilight_shifted").source
    assert cmaps.cmap_info("twilight_shifted").kind == "cyclic"
    with pytest.raises(TypeError):
        cmaps.CMAPS["other"] = cmaps.CMAPS["sauron"]
    with pytest.raises(KeyError):
        cmaps.cmap_info("not-in-the-catalogue")


def test_scheme_is_local_serializable_and_validated():
    before = matplotlib.rcParams["image.cmap"]
    colors = cmaps.ColorScheme()
    assert (colors.density, colors.velocity, colors.phase) == ("arepo_cubehelix", "sauron", "twilight_shifted")
    custom = replace(colors, density="plasma", velocity="RdBu_r", accent="tab:orange")
    assert colors.xray == "inferno"
    for role in ("density", "temperature", "velocity", "dispersion", "depth", "residual", "phase", "xray"):
        assert cmaps.cmap_info(getattr(colors, role)).source
    assert cmaps.ColorScheme(**json.loads(json.dumps(asdict(custom)))) == custom
    assert cmaps.ColorScheme() == colors
    with pytest.raises(FrozenInstanceError):
        colors.density = "plasma"
    with pytest.raises(ValueError, match="missing_map"):
        replace(colors, density="missing_map")
    with pytest.raises(ValueError, match="accent"):
        replace(colors, accent="#QQQQQQ")
    with pytest.raises((ValueError, TypeError)):
        replace(colors, phase=None)
    assert get_cmap() is cmaps.sauron_cmap
    assert matplotlib.rcParams["image.cmap"] == before
    image = ImageData(np.arange(4).reshape(2, 2))
    assert image.display.draw(ax=Figure().subplots()).cmap.name == before


def test_core_import_and_actionable_error_without_cmyt():
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert any(req.startswith("cmyt") for req in project["optional-dependencies"]["image"])
    assert not any(req.startswith("cmyt") for req in project["dependencies"])
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pynbodyext.plot.image import cmaps
cmaps.ColorScheme()
assert 'matplotlib.pyplot' not in sys.modules and 'cmyt' not in sys.modules
sys.modules['cmyt'] = None
assert cmaps.get_cmap('arepo_cubehelix').N == 256
try:
    cmaps.get_cmap('cmyt.arbre')
except ImportError as exc:
    assert 'cmyt' in str(exc) and '[image]' in str(exc)
else:
    raise AssertionError('Missing optional map must never silently change the colours')
""",
        ],
        check=True,
    )


def test_first_explicit_yt_draw_loads_original_maps():
    if importlib.util.find_spec("cmyt") is None:
        pytest.skip("Requires the optional image extra")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import matplotlib
import numpy as np
from matplotlib.figure import Figure
from pynbodyext.plot.image import ImageData, cmaps
assert 'cmyt' not in sys.modules
data = ImageData(np.arange(9).reshape(3, 3))
ax = Figure().subplots()
artist = data.display.draw(ax=ax, cmap='cmyt.arbre')
assert 'cmyt' in sys.modules
import cmyt
x = np.linspace(0, 1, 256)
np.testing.assert_array_equal(artist.cmap(x), cmyt.arbre(x))
for name in ('arbre', 'dusk', 'kelp', 'xray'):
    for suffix in ('', '_r'):
        key = name + suffix
        np.testing.assert_array_equal(cmaps.get_cmap('cmyt.' + key)(x), getattr(cmyt, key)(x))
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("name", ["arepo_cubehelix_50_r", "cmyt.dusk"])
def test_scheme_across_images_panels_and_recordings(tmp_path, name):
    if name.startswith("cmyt.") and importlib.util.find_spec("cmyt") is None:
        pytest.skip("Requires the optional image extra")
    colors = cmaps.ColorScheme(density=name)
    scene, view = setup_scene()
    image = scene.observe(view).image("rho")
    before = image.data.copy()
    style = MapStyle(cmap=colors.density, vmin=1, vmax=20)
    grid = viz.panels({"rho": image}, axes={"rho": Figure().subplots()}, style=style)
    artist = grid["rho"].artist
    np.testing.assert_array_equal(artist.to_rgba(before), style.to_rgba(before))
    viewer = viz.explore(scene, view)
    viewer.set_colormap(colors.density, limits=(1, 20))
    path = tmp_path / "view.json"
    viewer.export_recipe(path)
    replay = viz.replay(path, source=scene)
    replay.show(ax=Figure().subplots())
    assert replay.artist.cmap.name == artist.cmap.name == colors.density
    assert replay.artist.get_clim() == (1, 20)
    np.testing.assert_array_equal(replay.observe().image("rho").data, before)
    np.testing.assert_array_equal(image.data, before)
    replay.disconnect()


def test_project_file_and_recorded_velocity_take_precedence(tmp_path):
    from examples.viz_explore import viewers

    assert cmaps.ColorScheme.from_json("examples/colors.json") == cmaps.ColorScheme()
    path = tmp_path / "颜色.json"
    path.write_text('{"density":"magma", "velocity":"sauron_r"}', encoding="utf-8-sig")
    colors = cmaps.ColorScheme.from_json(path)
    assert colors == cmaps.ColorScheme(density="magma", velocity="sauron_r")
    source, _ = setup_scene()
    # An existing recording owns the velocity style. The new column uses the project colours.
    velocity = viz.explore(source, viz.view(viz.Camera((0, 0, 0), (0, 0, 1), 4, 4, 8)).integral("rho"))
    velocity.set_colormap("plasma")
    column, motion = viewers(source, replay=velocity.export_recipe(), colors=colors)
    for viewer, expected in ((column, "magma"), (motion, "plasma")):
        viewer.show(ax=Figure().subplots())
        assert viewer.artist.cmap.name == expected
        viewer.disconnect()
    path.write_text('{"velocty":"magma"}', encoding="utf-8")
    with pytest.raises((ValueError, TypeError), match="velocty"):
        cmaps.ColorScheme.from_json(path)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        cmaps.ColorScheme.from_json(path)


def test_first_use_of_a_provider_name_in_overlays_tiles_and_scatter(tmp_path, monkeypatch):
    from test_plot_image_bins import make_sim
    from pynbodyext.calculate import Bin1D

    # A name absent from Matplotlib must reach the resolver at each entry point,
    # regardless of providers that another test may have loaded.
    def resolve(name=None):
        return get_cmap("magma" if name == "cmyt.test" else name)

    monkeypatch.setattr(cmaps, "get_cmap", resolve)
    scene, view = setup_scene()
    obs = scene.observe(view)
    panel = viz.panels(obs, fields=["rho"], axes={"rho": Figure().subplots()})["rho"]
    name = "cmyt.test"
    assert panel.particles([[0, 0, 0]], c=[1], cmap=name).cmap.name == "magma"
    flow = panel.image.with_data(np.ones(panel.image.shape), units="km s^-1")
    assert panel.streamlines(flow, flow, color=obs.image("T").data, cmap=name).lines.cmap.name == "magma"
    path = tmp_path / "tiles.h5"
    viz.write_tiles(path, scene.source, view, tile_shape=(3, 4))
    browser = viz.TileBrowser(path, "rho", ax=Figure().subplots(), cmap=name)
    assert browser.artist.cmap.name == "magma"
    browser.disconnect()
    profile = Bin1D("r", vmin=1, vmax=50, nbins=3, alias="r", units="kpc")(make_sim())
    scatter = profile.plot("r", "mass.sum", ax=Figure().subplots(), kind="scatter", c=[1, 2, 3], cmap=name)
    assert scatter.cmap.name == "magma"
