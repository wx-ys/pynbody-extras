"""Camera projection and observing conventions for optically thin emission."""

import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.properties import xray_band_table


def project(redshift=0, camera=None, **options):
    # A constant differential coefficient makes the rest-frame band
    # correction and both dimming factors independently calculable.
    table = xray_band_table(
        [1e5, 1e7],
        [0.5, 1, 2, 4, 8],
        np.full((2, 4), 1e-23),
        bands={"soft": (0.5, 1), "hard": (1, 3)},
        redshift=redshift,
    )
    if camera is None:
        camera = viz.Camera((0, 0, 0), (0, 0, 1), (3, 1), 2, (3, 2))
    inputs = dict(temperature=SimArray([1e6, 3e6], "K"), electron_density=[2, 1], hydrogen_density=[1, 1])
    return viz.xray_maps(camera, [[0, 0, -0.5], [0, 0, 0.5]], table, **(inputs | options))


def test_example_normalizes_pc_and_kpc_before_recentering(monkeypatch):
    from types import SimpleNamespace

    from examples import viz_xray

    def particles(snapshot, *, fields, center, radius):
        yield {**dict.fromkeys(fields, np.ones(1)), "Coordinates": np.array([[10.1, 20.0, 30.0]])}

    monkeypatch.setattr(viz_xray, "inspect_arepo", lambda *a, **kw: SimpleNamespace(boxsize_kpc=1000))
    monkeypatch.setattr(viz_xray, "iter_arepo_particles", particles)
    center = SimArray([10000.0, 20000, 30000], "pc")
    _, source, _ = viz_xray.read_gas("snapshot", center, SimArray(2000, "pc"))
    np.testing.assert_allclose(source["sites"], [[0.1, 0, 0]], atol=1e-12)


def test_energy_photons_dimming_and_counts():
    sky = project()
    far = project(1)
    length = units.kpc.ratio("cm")
    assert sky.energy["soft"].data.shape == (2, 3)
    np.testing.assert_allclose(sky.energy["soft"].data, 1e-23 * 0.5 * 3 * length / (4 * np.pi))
    ph = 1e-23 * np.log(2) * 3 * length / (4 * np.pi * units.Unit("keV").ratio("erg"))
    np.testing.assert_allclose(sky.photon["soft"].data, ph)
    np.testing.assert_allclose(sky.temperature["soft"].data, 5e6 / 3)
    np.testing.assert_allclose(far.energy["soft"].data, sky.energy["soft"].data * 2 / 16)
    np.testing.assert_allclose(far.photon["soft"].data, sky.photon["soft"].data / 8)
    np.testing.assert_allclose(sky.hardness().data, 0.6)
    np.testing.assert_allclose(sky.hardness(photon=True).data, np.log(1.5) / np.log(6))
    counts = sky.expected_counts("soft", distance="1 Mpc", area="0.1 m^2", exposure="1 s")
    np.testing.assert_allclose(counts.data, ph * 1000 * 0.5 / 1e6)
    with pytest.raises(ValueError, match="distance"):
        sky.expected_counts("soft", area=100, exposure=100)


def test_excluded_sites_retain_geometry():
    sky = project(include=[True, False], temperature=[1e6, np.nan])
    np.testing.assert_allclose(sky.energy["soft"].data, project().energy["soft"].data * 2 / 3)
    np.testing.assert_allclose(sky.temperature["soft"].data, 1e6)
    np.testing.assert_array_equal(sky.valid, [True, False])
    dark = project(include=[False, False])
    assert not dark.photon["hard"].data.any()
    assert np.isnan(dark.temperature["soft"].data).all()
    assert np.isnan(dark.hardness().data).all()
    with pytest.raises(ValueError, match="include"):
        project(include=[1, 0])
    with pytest.raises(ValueError, match="shape"):
        project(temperature=[5e5])
    with pytest.raises(ValueError):
        project(temperature=[1e4, 1e6])
    cut = project(temperature=[1e4, 1e6], bounds="zero")
    np.testing.assert_array_equal(cut.valid, [False, True])
    np.testing.assert_allclose(cut.temperature["soft"].data, 1e6)


def test_camera_rejects_nested_units_and_converts_wrapped_density():
    density = SimArray([2e6, 1e6], "m^-3")
    expected = project().energy["soft"].data
    for column in (density, np.ma.array(density, mask=False)):
        np.testing.assert_allclose(project(electron_density=column).energy["soft"].data, expected)
    with pytest.raises(ValueError, match="unit"):
        project(electron_density=[SimArray(2e6, "m^-3"), SimArray(1e6, "m^-3")])


def test_radial_counts_respect_detector_order_and_no_extra_distance_factor():
    cam = viz.Camera.panorama((0, 0, 0), (0, 0, 1), 2, (7, 5))
    sky = project(camera=cam, electron_density=[1, 1])
    counts = sky.expected_counts("soft", exposure=20, area=10)
    np.testing.assert_allclose(counts.data, 200 * sky.photon["soft"].data * np.asarray(cam.solid_angle).T)
    for kw in ({"distance": 100}, {"area": 0}, {"exposure": -1}):
        with pytest.raises(ValueError):
            sky.expected_counts("soft", **({"area": 10, "exposure": 20} | kw))
