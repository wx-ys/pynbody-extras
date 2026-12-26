"""SPH precision, scoped particle access and replay for the six-panel zoom."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.sph import renderers

from examples import _zoom_maps as zoom


@pytest.mark.parametrize("approximate", [False, True])
def test_dm_approximation_does_not_change_the_slab_or_depth(monkeypatch, approximate):
    sim = pynbody.new(dm=6)
    pos = np.array([[i, i, z] for i, z in enumerate([0, 5, 4.5, 7, 5.5, 10])], dtype=float)
    sim["pos"] = SimArray(pos.copy(), "kpc")
    sim.properties["boxsize"] = SimArray(10.0, "kpc")
    calls = []

    def pipeline(particles, **kw):
        calls.append((kw["approximate_fast"], kw["restrict_depth"], len(particles)))
        if len(particles) == 3:
            assert particles.immediate_mode

        def draw():
            if len(particles) == 3:
                assert particles.immediate_mode
            return np.array(particles["x"])

        return SimpleNamespace(render=draw)

    monkeypatch.setattr(renderers, "make_render_pipeline", pipeline)
    data = zoom._dm_maps(
        sim,
        np.array([3.0, 5.0, 5.0]),
        1.0,
        np.array([4.0, 3.0, 5.0]),
        np.array([2.0, 2.0, 2.0]),
        24,
        approximate=approximate,
    )
    assert calls == [(False, False, 6), (False, False, 3), (approximate, True, 3), (approximate, True, 6)]
    np.testing.assert_array_equal(data["slab"], [-4, -3, -1])
    np.testing.assert_array_equal(data["zoom"], [-3, -2, 0])
    np.testing.assert_array_equal(sim["pos"], pos)
    assert not sim.immediate_mode


def test_ivu_matches_upstream_dust_free_rgb_for_each_mode(monkeypatch):
    """Both fine and coarse kernels reach the projected detector."""
    rng = np.random.default_rng(71)
    sample = pynbody.new(star=96)
    sample["pos"] = SimArray(rng.uniform(-4, 4, (96, 3)), "kpc")
    sample["mass"] = SimArray(np.ones(96), "Msol")
    sample["rho"] = SimArray(np.full(96, 5.0), "Msol kpc^-3")
    sample["smooth"] = SimArray(rng.uniform(0.05, 0.65, 96), "kpc")
    for band in "IVU":
        sample[band + "_lum_den"] = SimArray(rng.uniform(0.1, 1, 96), "pc^-3")
    monkeypatch.setitem(pynbody.config, "number_of_threads", 2)
    images = []
    # 328 pixels activates the two-level approximation in pynbody 2.8.
    for approximate in (False, True):
        with monkeypatch.context() as reference, np.errstate(divide="ignore"):
            reference.setattr(
                renderers, "make_render_pipeline", partial(renderers.make_render_pipeline, approximate_fast=approximate)
            )
            expected = pynbody.plot.stars.render(
                sample, width=10.0, resolution=328, dynamic_range=3, with_dust=False, return_image=True, noplot=True
            )
        actual = zoom._stellar_rgb(sample, 10.0, 328, 3, approximate=approximate)
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected)
        images.append(actual)
    assert not np.array_equal(*images)


def _snapshot():
    rng = np.random.default_rng(77)
    sim = pynbody.new(dm=128, star=64)
    sim.properties.update(a=1.0, h=1.0, time=pynbody.units.Unit("13.8 Gyr"), omegaM0=0.3, omegaL0=0.7)
    sim.properties["boxsize"] = pynbody.units.Unit("35 Mpc")
    sim["mass"] = SimArray(np.full(len(sim), 1e7), "Msol")
    sim["pos"] = SimArray(17.5 + rng.normal(0, 0.002, (len(sim), 3)), "Mpc")
    sim["vel"] = SimArray(rng.normal(0, 5, (len(sim), 3)), "km s^-1")
    sim.star["aform"] = SimArray(np.full(64, 0.5), "1")
    sim.star["metals"] = SimArray(np.full(64, 0.02), "1")
    return sim


@pytest.mark.parametrize("flags", [[], ["--approximate"]])
def test_cli_saves_requested_snapshot_mode(tmp_path, monkeypatch, flags):
    from examples import zoom_panels

    monkeypatch.setitem(pynbody.config, "number_of_threads", 2)
    monkeypatch.setitem(pynbody.config["sph"], "smooth-particles", 32)
    monkeypatch.setattr(pynbody, "load", lambda path: _snapshot())
    monkeypatch.setattr(pynbody.analysis.halo, "center", lambda *args, **kwargs: (0.5 + np.array(zoom.SHIFT)) * 35)
    monkeypatch.setattr(pynbody.analysis.halo, "virial_radius", lambda *args, **kwargs: 0.015)
    bundle = tmp_path / "frame.npz"
    args = [
        "--snapshot",
        "run",
        "--resolution",
        "32",
        "--save-maps",
        str(bundle),
        "--output",
        str(tmp_path / "plot.png"),
    ]
    zoom_panels.main([*args, *flags])
    data = zoom.read(bundle)
    assert bool(data["approximate"]) == bool(flags)
    assert data["spin_family"] == "star"
    for key in ("group", "galaxy"):
        assert data[key].shape == (32, 32, 3)
        assert np.isfinite(data[key]).all() and data[key].max() > 0


@pytest.mark.parametrize("flags", [[], ["--bundle", "old.npz"]])
def test_cli_rejects_approximation_without_a_snapshot(flags, capsys):
    from examples import zoom_panels

    with pytest.raises(SystemExit):
        zoom_panels.main([*flags, "--approximate"])
    assert "--approximate requires --snapshot" in capsys.readouterr().err


def test_sparse_stars_keep_nonempty_rgb(monkeypatch):
    from pynbody.sph import renderers

    image = np.zeros((128, 128))
    image[64, 64] = 1
    renderer = SimpleNamespace(render=lambda: image, set_quantity=lambda _: None)
    monkeypatch.setattr(renderers, "make_render_pipeline", lambda *a, **kw: renderer)
    out = zoom._stellar_rgb(SimpleNamespace(s=None), 50.0, 128, 3, approximate=False)
    assert np.isfinite(out).all() and out.max() == 1
    image[:] = 0
    assert not np.any(zoom._stellar_rgb(SimpleNamespace(s=None), 50.0, 128, 3, approximate=False))


def test_single_luminous_pixel_is_visible_after_psf(tmp_path, monkeypatch):
    from examples import render_stellar_dust as dust
    from pynbodyext.viz import Camera

    camera = Camera([0] * 3, [0, 0, 1], 1, 1, (416, 260))
    image = np.zeros((260, 416, 3))
    image[130, 208] = 1.0
    frame = SimpleNamespace(
        camera=camera, rgb=image, transmittance=np.ones(image.shape[:2]), coverage=np.ones(image.shape[:2])
    )
    monkeypatch.setattr(dust, "elapsed_time", lambda _: SimArray(1.0, "Myr"))
    output = tmp_path / "sparse.png"
    dust.save_comparison(tmp_path, frame, frame, 0.1, output)
    assert output.is_file()
