"""Render complete stellar comparisons without changing measurements or axes."""

import warnings
from itertools import pairwise

import numpy as np
import pytest
from pynbody.array import SimArray
from stellar_helpers import field, planted, tracers

from pynbodyext import properties as p, viz
from pynbodyext.calculate import ValueCodec


def _assigned():
    sim = tracers([0.8, 0.5, 0.6, -0.7], [1, 1, 2, 3])
    sim["mass"][:] = [1, 2, 3, 4]
    features = p.StellarKinematics(field(), axis=(0, 0, 1))(sim)
    return features.with_membership(
        ("disk", "bulge", "halo"),
        [[1, 0, 0], [0.55, 0.45, 0], [0, 0, 0], [0.1, 0.9, 0]],
        rule="saved/v1",
        min_probability=0.7,
    )


@pytest.mark.parametrize("soft,percent", [(False, "10.0%"), (True, "25.0%")])
def test_overview_preserves_full_mass_on_cropped_detector_and_registered_pixels(soft, percent, monkeypatch):
    import matplotlib.pyplot as plt

    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(_assigned()))
    before = np.asarray(result.features.position).copy()

    def fail(*args, **kwargs):
        raise AssertionError("Drawing must only consume measured features.")

    monkeypatch.setattr(p.StellarFeatures, "orbits", fail)
    monkeypatch.setattr(p.StellarFeatures, "decompose", fail)
    monkeypatch.setattr(p.StellarKinematics, "calculate", fail)
    expected = viz.stellar_maps(result, soft=soft, components="disk", width=2.3, resolution=35, sigma=0)
    g = viz.stellar_overview(
        result,
        components=("disk", "halo"),
        soft=soft,
        width="2300 pc",
        resolution=35,
        sigma=0,
        min_effective=10,
        colors={"disk": "#112233"},
    )
    try:
        d = g["face.disk.surface_density"]
        assert percent in d.ax.get_title()
        reference = expected.image("disk.surface_density").data
        np.testing.assert_array_equal(d.image.data > 0, reference > 0)
        np.testing.assert_allclose(d.image.data, reference, rtol=8 * np.finfo(float).eps, atol=0)
        np.testing.assert_allclose(d.ax.lines[0].get_color(), np.array([1, 2, 3]) / 15)
        assert "face.bulge.surface_density" not in g.axes
        assert g["face.halo.surface_density"].ax.texts[0].get_text() == "No mass in view"
        assert g["edge.disk.velocity"].ax.texts[0].get_text() == "No resolved pixels"
        np.testing.assert_allclose([patch.radius for patch in g["face.total.surface_density"].ax.patches], [2, 3])
        assert d.camera.resolution == (35, 35)
        side = g["edge.disk.surface_density"]
        assert side.camera.resolution == (35, 18)
        np.testing.assert_allclose(np.diff(d.image.x_edges), np.diff(side.image.y_edges)[0])
        np.testing.assert_allclose(side.camera.normal, [0, -1, 0])
        assert d.artist.norm is side.artist.norm
        assert g.colorbars["face.disk.surface_density"] is g.colorbars["edge.total.surface_density"]
        assert g.colorbars["face.disk.surface_density"] is not g.colorbars["edge.disk.velocity"]
        assert g["phase.epsilon.energy_fraction"].camera is None
        np.testing.assert_array_equal(result.features.position, before)
    finally:
        plt.close(g.figure)


@pytest.mark.parametrize("count", [1, 2, 4, 5, 7])
def test_overview_layout_keeps_ticks_and_component_headers_clear(count):
    import matplotlib.pyplot as plt

    f = _assigned().features
    names = ("thin_disk", "thick_disk", "counter_disk", "bulge", "halo", "test_population")
    c = f.with_membership(names, np.eye(4, len(names)), rule="layout/v1")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="constrained_layout not applied.*")
        g = viz.stellar_overview(c, components=("total", *names[: count - 1]), resolution=24, bins=12)
        try:
            assert len(g.axes) == 3 * count + 3
            assert len({id(bar) for bar in g.colorbars.values()}) == 3
            g.figure.canvas.draw()
            top = [ax.get_tightbbox() for key, ax in g.axes.items() if key.startswith("phase.")]
            headers = [ax.title.get_window_extent() for key, ax in g.axes.items() if key.startswith("face.")]
            assert all(rect.y0 > label.y1 for rect in top for label in headers)
            assert all(a.x1 < b.x0 for a, b in pairwise(headers))
            assert all(a.x1 < b.x0 for a, b in pairwise(top))
        finally:
            plt.close(g.figure)


def test_overview_reuses_projected_covariances_and_has_one_phase_domain():
    import matplotlib.pyplot as plt

    f, _, _ = planted(36)
    n = len(f.ids)
    # Pair a fitted two-coordinate model with an independently specified detector.
    f.update(
        position=SimArray(np.column_stack([np.linspace(-8, 8, n), np.zeros((n, 2))]), "kpc"),
        velocity=SimArray(np.zeros((n, 3)), "km s^-1"),
        cylindrical_radius=SimArray(np.abs(np.linspace(-8, 8, n)), "kpc"),
        center=SimArray(np.zeros(3), "kpc"),
        bulk_velocity=SimArray(np.zeros(3), "km s^-1"),
        box_size=None,
    )
    f.valid[4] = False
    f.jp_over_jc[4] = np.nan
    c = f.decompose(n_components=4, columns=("energy_fraction", "epsilon"), warm_cut=0.43, cold_cut=0.83)
    g = viz.stellar_overview(c, cuts=True, radii=False, resolution=32, bins=20)
    try:
        for key in ("phase.epsilon.energy_fraction", "phase.epsilon.jp_over_jc", "phase.jp_over_jc.energy_fraction"):
            assert g[key].image.data.sum() == n - 1
        assert not g["phase.epsilon.jp_over_jc"].ax.patches
        assert not g["face.total.surface_density"].ax.patches
        assert g["face.total.surface_density"].image.data.sum() > 0
        fitted = g["phase.epsilon.energy_fraction"].ax
        assert len(fitted.patches) == 4
        np.testing.assert_allclose([line.get_xdata()[0] for line in fitted.lines[:2]], [0.43, 0.83])
        for i, patch in enumerate(fitted.patches):
            np.testing.assert_allclose(patch.center, c.model["means"][i, ::-1])
            key = c.names[c.model["groups"][i]]
            if f"face.{key}.surface_density" in g.axes:
                swatch = g[f"face.{key}.surface_density"].ax.lines[0].get_color()
                np.testing.assert_allclose(patch.get_edgecolor()[:3], swatch)
    finally:
        plt.close(g.figure)


def test_overview_does_not_guess_a_model_or_axis_and_rejects_foreign_options():
    s = _assigned()
    with pytest.raises(TypeError, match="measured StellarComponents"):
        viz.stellar_overview(s.features)
    with pytest.raises(ValueError, match="fitted mixture"):
        viz.stellar_overview(s, cuts=True, resolution=16)
    with pytest.raises(ValueError, match="Unknown component"):
        viz.stellar_overview(s, colors={"another": "teal"}, resolution=16)
    with pytest.raises(ValueError, match="Boolean"):
        viz.stellar_overview(s, soft=1)
    with pytest.raises(ValueError, match="bins"):
        viz.stellar_overview(s, bins=0)
    s.features["axis"] = np.full(3, np.nan)
    with pytest.raises(ValueError, match="axis"):
        viz.stellar_overview(s)
