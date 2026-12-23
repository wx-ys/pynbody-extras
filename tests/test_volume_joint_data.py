"""Joint rendering checks on gas and stellar particles of the AGORA disk."""

import h5py
import numpy as np
import pynbody
import pytest

from pynbodyext.imaging.volume import Camera, StellarLayer, TransferFunction, VoronoiVolume


@pytest.mark.data
def test_agora_star_uses_only_foreground_chords(_test_data):
    path = _test_data / "arepo" / "agora_100.hdf5"
    sim = pynbody.load(str(path))
    sim.physical_units()
    gas = VoronoiVolume.from_gas(sim.g, "rho")
    point = np.asarray(sim.s["pos"].in_units("kpc")[0], dtype=float)
    camera = Camera(point, [0, 0, 1], 1, 20, 1)
    layer = StellarLayer.from_stars(sim.s[:1], reference="1e5 Msol")
    opacity = TransferFunction().opacity("rho", reference="1e7 Msol kpc^-3", strength=0.1)
    frame = gas.render(camera, opacity, stars=layer)
    ids, dl = gas.chords(point - [0, 0, 10], point)
    tau = np.asarray(dl) @ np.asarray(gas["rho"].in_units("Msol kpc^-3"))[ids] / 1e8
    expected = float(sim.s["mass"].in_units("Msol")[0]) / 1e5 * np.exp(-tau)
    np.testing.assert_allclose(frame.rgb, expected, rtol=1e-9)
    assert 0 < frame.transmittance.item() < np.exp(-tau) < 1


@pytest.mark.data
def test_agora_example_uses_elapsed_code_time_and_joint_scene(_test_data):
    from examples.evolve_volume import elapsed_time, load_scene, transfer_function

    path = _test_data / "arepo" / "agora_100.hdf5"
    assert float(elapsed_time(path).in_units("Myr")) == pytest.approx(97.815, rel=1e-4)
    scene = load_scene(path, gradients=True)
    assert len(scene.stars.positions) == 15848
    camera = Camera([500, 500, 501], [0, 0, 1], (26, 16.25), 18, (32, 20))
    tf = transfer_function()
    diffuse = scene.gas.render(camera, tf)
    joint = scene.render(camera, tf, batch_size=32)
    assert np.isfinite(joint.rgb).all()
    np.testing.assert_allclose(joint.transmittance, diffuse.transmittance, atol=1e-12)
    assert (joint.rgb - diffuse.rgb).max() > 0
    np.testing.assert_array_less(-1e-10, joint.rgb - diffuse.rgb)


def test_clock_rejects_cosmological_or_incomplete_headers(tmp_path):
    from examples.evolve_volume import elapsed_time

    path = tmp_path / "epoch.hdf5"
    with h5py.File(path, "w") as data:
        data.create_group("Header").attrs.update(Time=0.25, UnitLength_in_cm=3e21, UnitVelocity_in_cm_per_s=1e5)
        data.create_group("Parameters").attrs["ComovingIntegrationOn"] = 1
    with pytest.raises(ValueError, match="comoving|cosmological"):
        elapsed_time(path)
    with h5py.File(path, "r+") as data:
        del data["Parameters"].attrs["ComovingIntegrationOn"]
    with pytest.raises(ValueError):
        elapsed_time(path)
