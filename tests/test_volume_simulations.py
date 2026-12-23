"""Real AREPO fields and an end-to-end visualization with fixed physical scales."""

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D
from pynbodyext.imaging.volume import Camera, TransferFunction


@pytest.mark.data
def test_agora_shared_camera_and_velocity_window(_test_data, tmp_path):
    from examples.render_volume import build_scene, draw_example, velocity_transfer

    scene, camera, selected_mass = build_scene(_test_data / "arepo" / "agora_100.hdf5", resolution=(60, 40, 24))
    original = scene["density"].copy()
    column = scene.project(camera, field="density")
    dy, dx = column.pixel_size
    assert column.shape == (40, 60)
    assert column.units.ratio("Msol kpc^-2") == pytest.approx(1)
    assert column.data.sum() * dx * dy == pytest.approx(selected_mass, rel=1e-11)
    assert 6.9e9 < selected_mass < 7.1e9
    tf = velocity_transfer(0.45)
    frame = scene.render(camera, tf, batch_size=127)
    np.testing.assert_allclose(frame.coverage, 1.0, atol=1e-13)
    np.testing.assert_allclose(frame.transmittance, np.exp(-0.45 * column.data / 1e7), rtol=1e-11)
    np.testing.assert_array_equal(scene["density"], original)
    assert np.isfinite(frame.rgb).all() and np.all(frame.rgb.max(axis=(0, 1)) > 0)
    assert np.any(frame.rgb < scene.render(camera, velocity_transfer(0)).rgb)
    path = tmp_path / "agora.png"
    draw_example(column, frame, path, inclination=57, tau10=0.45)
    assert path.read_bytes().startswith(b"\x89PNG")


@pytest.mark.data
def test_cosmological_box_density_and_transparent_integral(_test_data):
    sim = pynbody.load(_test_data / "arepo" / "cosmobox_015.hdf5")
    sim.physical_units()
    side = float(sim.properties["boxsize"].in_units("kpc", **sim.conversion_context()))
    shape = (32, 24, 16)
    x, y, z = (Bin1D(k, edges=np.linspace(0, side, n + 1)) for k, n in zip("xyz", shape, strict=True))
    bins = x @ y @ z
    density = bins.queries.deposit("mass", method="cic", periodic=True).density
    volume = bins[density].volume(sim.gas)
    camera = Camera([side / 2] * 3, [0, 0, 1], side, side, shape[:2])
    column = volume.project(camera)
    np.testing.assert_allclose(
        column.data.sum() * side**2 / (32 * 24), sim.gas["mass"].in_units("Msol").sum(), rtol=2e-10
    )
    tf = TransferFunction().constant(color="white", weight_field="values", reference="1e6 Msol kpc^-3")
    result = volume.render(camera, tf)
    np.testing.assert_allclose(result.rgb[..., 0], column.data / 1e6, rtol=1e-12)
    np.testing.assert_allclose(result.transmittance, 1)
    np.testing.assert_allclose(result.coverage, 1)
