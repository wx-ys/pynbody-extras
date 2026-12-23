"""Compare direct AREPO ray tracing to independent all-site density integrals.

The column and chord references below were obtained by forming the lower
envelope of squared distances along each ray. For unit direction d and
generator offset p from the ray start, sort all sites by d·p, discard
dominated lines in |p|² - 2t(d·p), and clip the remaining intervals to the
ray. For the periodic x rays, use the nearest y and z images and three
copies along x shifted by -L, 0 and L. Density is in Msol/kpc³.
"""

import numpy as np
import pynbody
import pytest

from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume


def _check_ray(scene, density, start, end, count, column):
    indices, lengths = scene.chords(start, end)
    assert indices.shape == lengths.shape == (count,)
    assert lengths.units.ratio("kpc") == pytest.approx(1)
    assert np.all(lengths > 0)
    assert float(lengths.sum()) == pytest.approx(np.linalg.norm(end - start), rel=1e-12)
    integral = np.asarray(density)[indices] @ np.asarray(lengths)
    assert integral == pytest.approx(column, rel=1e-9)
    reverse, backward = scene.chords(end, start)
    np.testing.assert_array_equal(reverse, indices[::-1])
    np.testing.assert_allclose(backward, lengths[::-1], atol=1e-10, rtol=1e-10)
    return indices, lengths


@pytest.mark.data
def test_agora_central_and_oblique_density_columns(_test_data):
    sim = pynbody.load(_test_data / "arepo" / "agora_100.hdf5")
    sim.physical_units()
    gas = sim.gas
    center = np.asarray(gas["pos"].in_units("kpc"))[np.argmin(gas["phi"])]
    density = gas["rho"].in_units("Msol kpc^-3")
    scene = VoronoiVolume.from_gas(gas, "rho")
    central = 445606555.0915061
    _, lengths = _check_ray(scene, density, center - [0, 0, 18], center + [0, 0, 18], 64, central)
    assert float(lengths.min()) == pytest.approx(0.00274384241, abs=1e-10)
    delta = np.array([6.0, 9.2, 15.0])
    _check_ray(scene, density, center - delta, center + delta, 89, 432620193.0585391)

    camera = Camera(center, [0, 0, 1], (10, 6), 36, (5, 3))
    column = scene.project(camera, field="rho")
    assert column.shape == (3, 5)
    assert column.units.ratio("Msol kpc^-2") == pytest.approx(1)
    assert column.data[1, 2] == pytest.approx(central, rel=1e-9)

    # Equal emission and absorption coefficients give I = 1 - exp(-tau).
    reference = "1e8 Msol kpc^-3"
    transfer = TransferFunction().constant(color="red", weight_field="rho", reference=reference)
    frame = scene.render(camera, transfer.opacity("rho", reference=reference), batch_size=4)
    tau = column.data / 1e8
    np.testing.assert_allclose(frame.coverage, 1, rtol=1e-12)
    np.testing.assert_allclose(frame.transmittance, np.exp(-tau), rtol=1e-10)
    np.testing.assert_allclose(frame.rgb[..., 0], -np.expm1(-tau), rtol=1e-10)
    np.testing.assert_array_equal(frame.rgb[..., 1:], 0)


@pytest.mark.data
def test_cosmobox_periodic_images_across_the_seam_and_a_whole_box(_test_data):
    sim = pynbody.load(_test_data / "arepo" / "cosmobox_015.hdf5")
    comoving = VoronoiVolume.from_gas(sim.gas, "rho", boxsize=sim.properties["boxsize"])
    sim.physical_units()
    side = float(sim.properties["boxsize"].in_units("kpc", **sim.conversion_context()))
    density = sim.gas["rho"].in_units("Msol kpc^-3")
    scene = VoronoiVolume.from_gas(sim.gas, "rho", boxsize=side)
    span = np.array([side, 0, 0])
    complete = 1722352.814776095
    indices, _ = _check_ray(scene, density, np.zeros(3), span, 80, complete)
    # The two endpoints belong to different periodic images of the same gas cell.
    assert indices[0] == indices[-1]
    _check_ray(scene, density, -0.01 * span, 0.01 * span, 4, 8984.849186898135)
    camera = Camera(span / 2, [1, 0, 0], side, side, 1)
    column = scene.project(camera, field="rho")
    assert column.data[0, 0] == pytest.approx(complete, rel=1e-9)
    raw = comoving.project(camera, field="rho")
    assert raw.data[0, 0] * raw.units.ratio("Msol kpc^-2") == pytest.approx(complete, rel=1e-9)
    transfer = TransferFunction().constant(color="white", weight_field="rho", reference="1e6 Msol kpc^-3")
    frame = scene.render(camera, transfer)
    np.testing.assert_allclose(frame.rgb, complete / 1e6, rtol=1e-9)
    np.testing.assert_allclose(frame.coverage, 1, rtol=1e-12)
    np.testing.assert_array_equal(frame.transmittance, 1)
