"""Check the independent analytic field and the chart used for axisymmetric estimates."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.analysis.potential import PotentialModel, fit_potential, isochrone_potential
from pynbodyext.kernels.orbit_units import GRAVITY
from pynbodyext.util.camera import alignment_basis


@pytest.mark.parametrize("c", [3.0, 0.4, 0.01])
def test_oblate_gradient_archive_and_separation(c, tmp_path):
    field = isochrone_potential("1e11 Msol", "3000 pc", vertical_scale=c)
    p = np.random.default_rng(10).normal(size=(40, 3))
    potential, acc = field.evaluate(p)
    h = 1e-5
    for axis, d in enumerate(np.eye(3) * h):
        gradient = (field.potential(p + d) - field.potential(p - d)) / (2 * h)
        np.testing.assert_allclose(gradient, -acc[:, axis], rtol=8e-7, atol=2e-6)
    if c == 3:
        np.testing.assert_allclose(potential, -GRAVITY * 1e11 / (3 + np.sqrt(9 + (p**2).sum(1))))
    delta = np.sqrt(9 - c**2)
    x, w = np.meshgrid([0.2, 3.0, 97], [0.02, 0.3, 1.1])
    R, z = x * np.cos(w), np.hypot(x, delta) * np.sin(w)
    F = (x**2 + (delta * np.cos(w)) ** 2) * field.potential(np.stack((R, 0 * R, z), axis=2))
    np.testing.assert_allclose(np.diff(np.diff(F, axis=0), axis=1), 0, atol=3e-8)
    model = field + isochrone_potential(1e10, 1)
    model.save(tmp_path / "model")
    loaded = PotentialModel.load(tmp_path / "model")
    np.testing.assert_allclose(model.evaluate(p)[1], loaded.evaluate(SimArray(1000 * p, "pc"))[1])


def test_reference_validates_scales_and_central_singularity():
    for m, a, c in [(0, 1, 1), (1, -1, 1), (1, 0, 1), (1, 1, 0), (1, 1, np.nan)]:
        with pytest.raises(ValueError):
            isochrone_potential(m, a, vertical_scale=c)
    point = isochrone_potential(1e10, 0)
    with pytest.raises(ValueError, match="singular"):
        point.potential([0, 0, 0])
    assert point.potential([3, 4, 0]) == pytest.approx(-GRAVITY * 1e10 / 5)


@pytest.mark.parametrize("basis", ["hernquist", "plummer"])
def test_symmetry_projection_matches_independent_ring_average(basis):
    rng = np.random.default_rng(8)
    p = rng.normal(size=(500, 3))
    model = fit_potential(p, np.full(len(p), 1e8), basis=basis, nmax=3, lmax=6)
    before = model.components[0]["coefficients"].copy()
    normal, x, y = alignment_basis((0.1, -3, 4))
    symmetric = model.axisymmetric(axis=normal)
    angle = np.arange(40) * np.pi / 20
    R, z = np.abs(p[:16, :2]).T
    ring = R[:, None, None] * (np.outer(np.cos(angle), x) + np.outer(np.sin(angle), y))
    offset = (z[:, None] * normal)[:, None, :]
    reference = (model.potential(ring + offset) + model.potential(ring - offset)).mean(axis=1) / 2
    np.testing.assert_allclose(symmetric.potential(np.column_stack((R, 0 * R, z))), reference, rtol=1e-13)
    np.testing.assert_array_equal(before, model.components[0]["coefficients"])
    np.testing.assert_allclose(symmetric.potential(p), symmetric.axisymmetric().potential(p))
