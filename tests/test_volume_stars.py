"""Check point emission, subcell foreground optical depths and camera geometry."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.imaging.volume import Camera, CameraPath, JointScene, StellarLayer, TransferFunction, VoronoiVolume


def test_stellar_depth_reverses_without_changing_gas_coverage():
    gas = VoronoiVolume([[0, 0, -1], [0, 0, 1]], rho=[1, 3])
    stars = StellarLayer([[0, 0, -1.5], [0, 0, 0], [0, 0, 1.5]], np.eye(3))
    tf = TransferFunction().opacity("rho", reference=1)
    front, back = [Camera([0, 0, 0], [0, 0, d], 1, 4, 1) for d in (1, -1)]
    scene = JointScene(gas, stars)
    frames = list(CameraPath([front, back]).render(scene, tf))
    for frame, tau in zip(frames, ([0.5, 2, 6.5], [7.5, 6, 1.5]), strict=True):
        np.testing.assert_allclose(frame.rgb[0, 0], np.exp(-np.array(tau)))
        np.testing.assert_allclose(frame.coverage, 1)
        np.testing.assert_allclose(frame.transmittance, np.exp(-8))
    pure = gas.render(front, tf)
    np.testing.assert_array_equal(pure.rgb, 0)
    light = tf.constant(color="white")
    together = gas.render(front, light, stars=stars)
    np.testing.assert_allclose(together.rgb, gas.render(front, light).rgb + frames[0].rgb)


def test_cartesian_clipped_entry_and_stars_outside_gas():
    gas = VolumeData(axes=("z", "x", "y"), edges=([-1, 1], [-1, 1], [-1, 1]), rho=np.full((1, 1, 1), 2.0))
    cam = Camera([0, 0, 0], [0, 0, 1], 3, 6, 3)
    stars = StellarLayer([[0, 0, -2], [0, 0, 0], [0, 0, 2]], np.eye(3))
    tf = TransferFunction().opacity("rho", reference=1)
    frame = gas.render(cam, tf, stars=stars, batch_size=1)
    np.testing.assert_allclose(frame.rgb[1, 1], np.exp(-np.array([0.0, 2.0, 4.0])))
    assert frame.coverage[1, 1] == pytest.approx(1 / 3)
    side = Camera([4, 0, 0], [0, 0, 1], 1, 6, 1)
    empty = JointScene(gas, StellarLayer([[4, 0, 0]], [[1, 0, 0]])).render(side, tf)
    np.testing.assert_array_equal(empty.rgb[0, 0], [1, 0, 0])
    assert empty.coverage.item() == 0
    assert "stars" in get_type_hints(VolumeData.render)


def test_nonfinite_gas_stays_transparent_at_its_original_depth():
    gas = VoronoiVolume([[0, 0, -1], [0, 0, 1]], rho=[np.nan, 2])
    stars = StellarLayer([[0, 0, -1], [0, 0, 1], [0, 0, 2]], np.eye(3))
    cam = Camera([0, 0, 0], [0, 0, 1], 2, 4, 1)
    frame = gas.render(cam, TransferFunction().opacity("rho", reference=1), stars=stars)
    np.testing.assert_allclose(frame.rgb[0, 0], np.exp(-np.array([0.0, 2.0, 4.0])))
    assert frame.coverage.item() == pytest.approx(0.5)


def test_detector_footprint_units_edges_and_detachment():
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[0.0, 0, 0], [5000.0, 0, 0]], "pc")
    sim["mass"] = SimArray([3.0, 20.0], "Msol")
    layer = StellarLayer.from_stars(sim.s, reference="1.5 Msol", color="blue", strength=2)
    sim["pos"][:] = 0
    sim["mass"][:] = 0
    gas = VoronoiVolume([[0, 0, 0]], rho=[0])
    cam = Camera([0, 0, 0], [0, 0, 1], 2, 2, 2)
    frame = gas.render(cam, TransferFunction(), stars=layer)
    np.testing.assert_allclose(frame.rgb[..., 2], 1)
    np.testing.assert_allclose(frame.rgb[..., :2], 0)
    only = StellarLayer([[-1.0, -1.0, 0], [1.0, 1.0, 0]], [[1, 0, 0], [0, 1, 0]])
    edge = gas.render(cam, TransferFunction(), stars=only, batch_size=1)
    np.testing.assert_allclose(edge.rgb[0, 0], [1, 0, 0])
    np.testing.assert_allclose(edge.rgb[1, 1], [0, 1, 0])


def test_perspective_distance_and_angular_order():
    cam = Camera.perspective([0, 0, 0], [0, 0, 1], 90, 3, (3, 1), near=1)
    gas = VoronoiVolume([[0, 0, 0]], rho=[1])
    stars = StellarLayer([[2, 0, 3], [0, 0, 0.5], [0, 0, -3], [0, 0, 5], [4, 0, 1]], np.ones((5, 3)))
    image = gas.render(cam, TransferFunction().opacity("rho", reference=1), stars=stars)
    np.testing.assert_allclose(image.rgb[0, 2], np.exp(1 - np.sqrt(13)))
    np.testing.assert_allclose(image.rgb[0, :2], 0, atol=1e-14)


def test_invalid_and_empty_stars():
    for x, rgb in (
        ([1], [[1, 2, 3]]),
        ([[0] * 3], [[1, 2, -1]]),
        ([[0] * 3], [[1, 2, np.inf]]),
        ([[0] * 3], [1, 2, 3]),
    ):
        with pytest.raises(ValueError):
            StellarLayer(x, rgb)
    gas = VoronoiVolume([[0, 0, 0]], rho=[1])
    camera = Camera([0, 0, 0], [0, 0, 1], 1, 1, 1)
    clear = gas.render(camera, TransferFunction(), stars=StellarLayer(np.empty((0, 3)), np.empty((0, 3))))
    np.testing.assert_array_equal(clear.rgb, 0)


def test_snapshot_before_star_formation():
    snapshot = pynbody.new(gas=4)
    stars = StellarLayer.from_stars(snapshot.s, reference="1e4 Msol")
    assert stars.positions.shape == stars.rgb.shape == (0, 3)
    with pytest.raises(ValueError):
        StellarLayer.from_stars(snapshot.s, reference=-1)


def test_star_layer_uses_snapshot_conversion_factors():
    snapshot = pynbody.new(star=1)
    snapshot.properties.update(a=0.25, h=0.5)
    snapshot["mass"] = SimArray([3.0], "Msol h^-1")
    snapshot["pos"] = SimArray([[2.0, 0, 0]], "kpc a h^-1")
    stars = StellarLayer.from_stars(snapshot.s, reference="2 Msol")
    np.testing.assert_allclose(stars.positions, [[1, 0, 0]])
    np.testing.assert_allclose(stars.rgb, 3)


def test_render_reconstructed_subsegments():
    gas = VoronoiVolume([[0, 0, 0]], rho=[2]).with_gradients(gradients={"rho": [[0, 0, 1]]}, limit=False)
    camera = Camera([0, 0, 0], [0, 0, 1], 1, 2, 1)
    stars = StellarLayer([[0, 0, 0]], [[1, 0, 0]])
    tf = TransferFunction().opacity("rho", reference=1)
    frame = gas.render(camera, tf, stars=stars, samples_per_cell=4)
    assert frame.rgb[0, 0, 0] == pytest.approx(np.exp(-1.5))
    assert frame.transmittance.item() == pytest.approx(np.exp(-4))
    with pytest.raises(ValueError):
        gas.render(camera, tf, samples_per_cell=0)
