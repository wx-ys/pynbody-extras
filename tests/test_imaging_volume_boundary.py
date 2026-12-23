"""Volume measurements remain independent of colour lookup and figure creation."""

import subprocess
import sys

import numpy as np
import pytest


def test_projection_and_linear_rgb_replay_without_plotting_imports():
    script = """
import json
import sys
import numpy as np
from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume

camera = Camera((0, 0, 0), (0, 0, 1), (4, 2), 2, (4, 2))
mesh = VoronoiVolume([[0, 0, -0.5], [0, 0, 0.5]], values=[2, 3])
tf = TransferFunction().constant(color=np.array([1, 0.25, 0], dtype=np.float32))
restored = TransferFunction.from_dict(json.loads(json.dumps(tf.to_dict())))
np.testing.assert_allclose(mesh.project(camera).data, np.full((2, 4), 5.0))
frame = mesh.render(camera, restored)
np.testing.assert_allclose(frame.multiband()["G"].data, np.full((2, 4), 0.5))
np.testing.assert_allclose(frame.to_rgb(white=2)[0, 0], [1, 0.25, 0])
for module in ("matplotlib", "pynbodyext.plot", "pynbodyext.calculate", "pynbodyext.viz"):
    assert module not in sys.modules, module
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_volume_public_names_resolve_to_one_implementation():
    from pynbodyext.imaging import volume
    from pynbodyext.plot import volume as public

    assert public.__all__ == volume.__all__
    for name in volume.__all__:
        assert getattr(public, name) is getattr(volume, name)
    assert volume.RenderResult.__module__ == "pynbodyext.imaging.volume.render"
    assert volume.TransferFunction.__module__ == "pynbodyext.imaging.volume.transfer"


@pytest.mark.parametrize(
    "color",
    [
        None,
        (0, 1),
        (0, 0, 0, 1),
        (-0.1, 0, 1),
        (0, 1.1, 1),
        (np.nan, 1, 0),
        (0, 1, np.inf),
        ("0", 0, 1),
        np.zeros((3, 1)),
        np.ma.array([1, 0, 0], mask=[False, True, False]),
        "none",
    ],
)
def test_invalid_transfer_colors_are_rejected_during_build_and_replay(color):
    from pynbodyext.imaging.volume import TransferFunction

    with pytest.raises(ValueError, match="color"):
        TransferFunction().constant(color=color)
    recipe = TransferFunction().constant(color=(0, 1, 0)).to_dict()
    recipe["layers"][0]["color"] = color
    with pytest.raises(ValueError, match="color"):
        TransferFunction.from_dict(recipe)


def test_named_colour_and_frame_draw_use_the_explicit_display_path():
    from matplotlib.figure import Figure

    from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume

    camera = Camera((0, 0, 0), (0, 0, 1), (6, 4), 2, (3, 2))
    mesh = VoronoiVolume([[0, 0, -0.5], [0, 0, 0.5]], values=[2, 3])
    tf = TransferFunction().constant(color="#8040ff")
    np.testing.assert_allclose(tf.to_dict()["layers"][0]["color"], [128 / 255, 64 / 255, 1])
    frame = mesh.render(camera, tf)
    original = frame.rgb.copy()
    ax = Figure().subplots()
    artist = frame.draw(ax, white=3, softening=0.2, interpolation="nearest")
    assert artist.axes is ax
    assert artist.origin == "lower"
    assert artist.get_interpolation() == "nearest"
    np.testing.assert_allclose(artist.get_extent(), [-3, 3, -2, 2])
    np.testing.assert_allclose(artist.get_array(), frame.to_rgb(white=3, softening=0.2))
    np.testing.assert_array_equal(frame.rgb, original)
