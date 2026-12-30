"""Convergence in cell probabilities and the distinction between aperture and global fractions."""

import numpy as np
import pytest

from pynbodyext import viz
from pynbodyext.analysis import schwarzschild as sc


def oscillator(q):
    return 5000 * (q * q).sum(1), -1.0e4 * q


def starts():
    r = np.arange(1.0, 8.0)
    return sc.orbit_starts(r[:, None] * [1, 0, 0], r[:, None] * [0, 100, 0], ids=np.arange(7))


@pytest.mark.parametrize("field", ["F", "losvd"])
def test_column_variation_mismatched_chunks_includes_lost_categories(tmp_path, field):
    camera = viz.Camera([0, 0, 0], [0, 0.8, 0.6], (7.0, 5.0), 20.0, (9, 7))

    def make(name, batch, seed, escape=None):
        lib = sc.build_library(
            oscillator, starts(), dt=0.3, steps=400, batch_size=batch, seed=seed, max_samples=64, escape_radius=escape
        )
        return lib.project(
            camera,
            velocity_edges=[-200.0, -100.0, 80.0, 180.0],
            psf=[[1, 2, 3]],
            mass_to_light=np.arange(1.0, 8.0),
            path=tmp_path / f"{name}.h5",
        )

    reference = make("a", 2, 10)
    same = make("b", 3, 10)
    other = make("c", 4, 11, 6.5)
    np.testing.assert_allclose(reference.compare(same, field=field).variation, 0.0, atol=1.0e-15)
    comparison = reference.compare(other, field=field)

    def probabilities(block):
        losses = [block.outside, block.psf_loss]
        if field == "losvd":
            losses.append(block.velocity_loss)
        return np.vstack([block.matrix(field).toarray() * block.mass_to_light, *losses])

    expected = np.abs(probabilities(other) - probabilities(reference)).sum(axis=0) / 2
    np.testing.assert_allclose(comparison.variation, expected, equal_nan=True)
    assert 0 < np.nanmax(expected) <= 1.000000000001 and np.isnan(expected[-1])
    comparison.save(tmp_path / "delta.h5")
    restored = sc.OrbitComparison.load(tmp_path / "delta.h5")
    np.testing.assert_allclose(restored.variation, expected, equal_nan=True)
    with pytest.raises(ValueError, match="Match"):
        reference.compare(sc.build_library(oscillator, starts(), dt=0.3, steps=400).project(camera))


def test_aperture_family_budget_with_unclassified_light_and_zero_signal(tmp_path):
    launch = sc.orbit_starts([[1, 0, 0], [0, 0, 0]], [[0, 100, 0], [0, 0, 0]])
    lib = sc.build_library(oscillator, launch, dt=0.4, steps=1800, classify=True, max_drift=None)
    assert lib.family.tolist() == ["tube", "unclassified"]
    view = lib.project(viz.Camera([0, 0, 0], [0, 0, 1], 5.0, 2.0, 5), mass_to_light=[2.0, 4.0], light_unit="W")
    fit = lib.fit(sc.OrbitConstraint(np.eye(2), [2.0, 2.0]))
    assert fit.family_fractions["unclassified"] == pytest.approx(0.5)
    all_pixels = view.family_budget(fit)
    np.testing.assert_allclose(all_pixels.fractions, [2 / 3, 1 / 3])
    assert all_pixels.total.units.ratio("W") == 1.0
    central = np.zeros((5, 5), dtype=bool)
    central[2, 2] = True
    middle = view.family_budget(fit, mask=central)
    np.testing.assert_allclose(middle.fractions, [0, 1])
    assert middle.detected == pytest.approx(0.5)
    central[:] = False
    central[0, 0] = True
    assert np.isnan(view.family_budget(fit, mask=central).fractions).all()
    assert middle.signature != all_pixels.signature
    middle.save(tmp_path / "central.h5")
    assert sc.OrbitComparison.load(tmp_path / "central.h5").mask[2, 2]


def test_density_only_target_and_reusable_equations(tmp_path):
    lib = sc.build_library(oscillator, starts(), dt=0.25, steps=30)
    cells = lib.intrinsic(([-4.0, 0.0, 3.0], [-4.0, 4.0], [-1.0, 1.0]), moments=False)
    target = cells.observe([[-1.0, 1.0, 0], [0, 0, 0], [4.0, 0.0, 0]], weight=[1.0, 2.0, 3.0])
    np.testing.assert_allclose(target.density.ravel(), [1 / 64, 2 / 48])
    assert target.budget["outside"] == pytest.approx(3.0)
    c = cells.constraint("density", target, covariance=[[2.0, 1.0], [1.0, 2.0]])
    c.save(tmp_path / "block.h5")
    restored = sc.OrbitConstraint.load(tmp_path / "block.h5")
    assert restored.signature == c.signature
    np.testing.assert_allclose(lib.fit(c).weights, lib.fit(restored).weights)
    with pytest.raises(ValueError, match="streaming"):
        cells.constraint("F", target, stream=True).save(tmp_path / "stream.h5")


def test_cold_stream_needs_a_velocity_origin():
    lib = sc.build_library(oscillator, starts(), dt=0.25, steps=30)
    camera = viz.Camera([0, 0, 0], [0, 0, 1], 10.0, 10.0, 1)
    values = ([[0, 0, 0]] * 2, [[0, 0, 1.0e8 + 0.5], [0, 0, 1.0e8 - 0.5]], [1.0, 1.0])
    raw = lib.project(camera).observe(*values)
    assert not raw.dispersion_resolved[0, 0] and np.isnan(raw.v_over_sigma[0, 0])
    centered = lib.project(camera, systemic_velocity=1.0e8).observe(*values)
    assert centered.dispersion[0, 0] == pytest.approx(0.5)
    assert centered.dispersion_resolved[0, 0]


def test_unresolved_roundoff_cannot_supply_an_aperture_dispersion():
    lib = sc.build_library(oscillator, starts(), dt=0.25, steps=30)
    camera = viz.Camera([0, 0, 0], [0, 0, 1], 10.0, 10.0, 1)
    view = lib.project(camera)
    # Seven identical bulk velocities can leave a positive roundoff
    # residual in the subtraction of the raw second moment.
    cold = view.observe([[0, 0, 0]] * 7, [[0, 0, 53.2]] * 7, np.ones(7))
    assert not cold.dispersion_resolved[0, 0]
    assert cold.dispersion[0, 0] == 0.0
    assert np.isnan(cold.v_over_sigma[0, 0])
    assert np.isnan(cold.kinematics()["apertures"]["v_over_sigma"][0])

    # A warm cell with negligible flux cannot resolve the global ratio either.
    wide = lib.project(viz.Camera([0, 0, 0], [0, 0, 1], 10.0, 10.0, (2, 1)))
    mixed = wide.observe(
        [[-2, 0, 0], [2, 0, 0], [2, 0, 0]], [[0, 0, 100.0], [0, 0, 1.0], [0, 0, -1.0]], [1e14, 1.0, 1.0]
    )
    assert mixed.dispersion_resolved[0, 1]
    assert np.isnan(mixed.kinematics()["apertures"]["v_over_sigma"][0])
