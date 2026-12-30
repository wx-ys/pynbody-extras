"""Registered display of predicted fields, family mixtures and sensitivity."""

import numpy as np
import pytest

from pynbodyext import viz
from pynbodyext.analysis.schwarzschild import OrbitMaps, build_library, compare_fits, orbit_starts


def field(q):
    return (q * q).sum(1) * 5000, -10000 * q


@pytest.fixture
def experiment():
    starts = orbit_starts([[1, 0, 0], [1, 0, 0], [0.6, 0.3, 0]], [[0, 100, 0], [0, -100, 0], [0, 0, 0]])
    lib = build_library(field, starts, dt=0.4, steps=2048, max_samples=256, classify=True)
    assert "tube" in lib.family and len(lib.family_counts) > 1
    camera = viz.Camera([0, 0, 0], [0, 0.6, 0.8], (2.4, 2), 3, (16, 12))
    view = lib.project(camera)
    target = view.predict([4, 1, 2])
    data = view.constraint("F", target, error=0.05)
    a = lib.fit(data, total_mass=7.0, regularization=0.2)
    b = lib.fit(data, total_mass=7.0, regularization=2.0, prior=[4, 2, 1])
    return lib, view, target, a, b


def test_model_minus_target_on_original_detector(experiment, tmp_path):
    from matplotlib import pyplot as plt

    lib, view, target, a, _ = experiment
    model = view.predict(a)
    residual = model.difference(target)
    residual.save(tmp_path / "residuals.h5")
    read = OrbitMaps.load(tmp_path / "residuals.h5")
    with pytest.raises(ValueError):
        read.kinematics([0.5])
    grid = viz.orbit_panels(target, model)
    assert grid.colorbars["model.velocity"] is grid.colorbars["target.velocity"]
    assert grid.colorbars["model.velocity"] is not grid.colorbars["residual.velocity"]
    panel = grid["residual.velocity"]
    assert panel.camera.to_dict() == view.geometry["camera"]
    assert panel.image.shape == (12, 16)
    np.testing.assert_allclose(panel.image.data, read.velocity, equal_nan=True)
    np.testing.assert_allclose(panel.image.data, model.velocity - target.velocity, equal_nan=True)
    assert np.isnan(panel.image.data[0, 0])
    vmin, vmax = panel.artist.get_clim()
    assert vmin == -vmax and vmax > 0
    grid.figure.canvas.draw()
    plt.close(grid.figure)
    original = np.asarray(model.F).copy()
    mask = np.asarray(target.F) > 0.1
    grid = viz.orbit_panels(target, model, kinematic_mask=mask)
    np.testing.assert_allclose(grid["model.brightness"].image.data, model.brightness)
    assert np.isnan(grid["model.velocity"].image.data[~mask]).all()
    np.testing.assert_array_equal(original, model.F)
    plt.close(grid.figure)
    wrong = lib.project(viz.Camera([0, 0, 0], [0, 0, 1], (2.4, 2), 3, (16, 12))).predict(a)
    with pytest.raises(ValueError, match="geometry"):
        viz.orbit_panels(wrong, model)
    with pytest.raises(ValueError):
        viz.orbit_panels(target, model, quantities=("F",), camera=panel.camera)


def test_family_panels_distribution_and_sensitivity(experiment):
    from matplotlib import pyplot as plt

    _, view, _, a, b = experiment
    grid = viz.orbit_family_panels(view, a, quantity="F")
    np.testing.assert_allclose(
        sum(grid[label + ".F"].image.data for label in a.family_fractions), grid["total.F"].image.data
    )
    assert grid.colorbars["tube.F"] is grid.colorbars["total.F"]
    grid.figure.canvas.draw()
    plt.close(grid.figure)
    h = {label: f.distribution([0, 0.8, 1.25], [-1.1, 0, 1.1]) for label, f in {"A": a, "B": b}.items()}
    dist = viz.orbit_distribution(h, marginals=True)
    np.testing.assert_allclose(dist["A"].image.data, h["A"].mass.T)
    dist.figure.canvas.draw()
    plt.close(dist.figure)
    with pytest.raises(ValueError, match="coordinate"):
        viz.orbit_distribution({"A": h["A"], "X": b.distribution([0, 0.8, 1.25], [-1.1, 0, 1.1], coordinate="epsilon")})
    validation = view.constraint("Fv", view.predict([3.0, 2.0, 1.0]))
    compare = compare_fits(a, b, validation=[validation])
    np.testing.assert_allclose(compare.validation_chi2, [a.score(validation), b.score(validation)])
    fig = viz.orbit_sensitivity(compare, labels=("Fiducial", "Prior"))
    np.testing.assert_allclose(fig.axes[2].lines[0].get_ydata(), compare.mass_l1)
    fig.canvas.draw()
    plt.close(fig)
