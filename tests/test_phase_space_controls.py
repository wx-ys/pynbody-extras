"""Accuracy against known phase volumes and explicit failure modes."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import (
    PhaseSpaceDensity,
    PhaseSpaceDistribution,
    phase_space_density,
    phase_space_distribution,
)


def test_six_dimensional_gaussian_matches_analytic_excess_mass():
    # For unit total mass, -log(f/f_peak) has the Gamma(3, 1) law.
    # Integrating the positive part gives the Gamma(4, 1) CDF.
    n = 8000
    q = np.random.default_rng(129).normal(size=(n, 6))
    z = np.linspace(10, 0, 65)
    peak = (2 * np.pi) ** -3
    expected = 1 - np.exp(-z) * (1 + z + z**2 / 2 + z**3 / 6)
    estimate = phase_space_density(q[:, :3], q[:, 3:], np.full(n, 1 / n))
    measured = estimate.distribution(peak * np.exp(-z))
    np.testing.assert_allclose(measured.excess_mass, expected, atol=0.065)
    truth = peak * np.exp(-0.5 * np.square(q).sum(axis=1))
    assert np.median(np.abs(np.log10(np.asarray(estimate.f) / truth))) < 0.13


def test_anisotropy_recovers_a_sheared_thin_component():
    n = 6000
    q = np.random.default_rng(855).normal(size=(n, 6))
    truth = 32 * np.exp(-0.5 * np.square(q).sum(axis=1)) / (2 * np.pi) ** 3
    q[:, 2] *= 0.125
    q[:, 3] += 3 * q[:, 1]
    q[:, 4] -= 2 * q[:, 0]
    q[:, 5] *= 0.25

    def error(metric):
        d = phase_space_density(q[:, :3], q[:, 3:], np.full(n, 1 / n), metric=metric)
        return np.median(abs(np.log10(np.asarray(d.f) / truth)))

    adaptive = error("adaptive")
    assert adaptive < 0.21 and adaptive < 0.7 * error("global")


def test_entropy_scales_follow_two_dispersions_at_fixed_mass():
    n = 6000
    q = np.random.default_rng(26).normal(size=(n, 6))
    truth = 0.5 * np.exp(-0.5 * np.square(q).sum(axis=1)) / ((2 * np.pi) ** 3 * 0.125**3)
    q[: n // 2, :3] *= 0.125
    q[n // 2 :, :3] += 12
    q[n // 2 :, 3:] *= 0.125
    d = phase_space_density(q[:, :3], q[:, 3:], np.full(n, 1 / n), metric="block")
    error = np.abs(np.log10(np.asarray(d.f) / truth))
    assert max(np.median(part) for part in np.split(error, 2)) < 0.16
    scales = np.asarray(d.position_width) / np.asarray(d.velocity_width)
    assert np.median(scales[: n // 2]) < 0.4 and np.median(scales[n // 2 :]) > 2


def test_identical_spatial_density_and_dispersion_can_hide_separate_streams():
    rng = np.random.default_rng(106)
    x, v = rng.normal(size=(2, 2048, 3))
    cold = v.copy()
    cold[:, 0] = np.sign(v[:, 0]) + 0.08 * v[:, 0]
    cold[:, 0] -= cold[:, 0].mean()
    cold[:, 0] *= v[:, 0].std() / cold[:, 0].std()
    np.testing.assert_allclose(cold.std(axis=0), v.std(axis=0))
    m = np.ones(len(x))
    centres = (x[:50], np.zeros_like(x[:50]))
    hot = phase_space_density(x, v, m, query=centres, metric="global")
    gap = phase_space_density(x, cold, m, query=centres, metric="global")
    assert np.median(gap.f) < 0.3 * np.median(hot.f)


def test_occupied_volume_and_excess_are_monotone_convex_and_additive_for_fixed_densities():
    rng = np.random.default_rng(906)
    f = rng.lognormal(size=1023)
    mass = rng.uniform(1, 5, size=len(f))
    t = np.r_[0, np.geomspace(0.02, 100, 108)]
    curve = phase_space_distribution(f, mass, t)
    a = phase_space_distribution(f[:400], mass[:400], t)
    b = phase_space_distribution(f[400:], mass[400:], t)
    for key in ("excess_mass", "mass_above", "volume_above", "count_above"):
        np.testing.assert_allclose(curve[key], np.asarray(a[key]) + np.asarray(b[key]))
        assert np.all(np.diff(curve[key]) <= 0)
    secants = np.diff(np.asarray(curve.excess_mass)) / np.diff(t)
    assert np.all(np.diff(secants) >= -1.0e-8)
    np.testing.assert_allclose(curve.bin_mass.sum(), mass.sum())
    np.testing.assert_allclose(curve.bin_volume.sum(), (mass / f).sum())
    np.testing.assert_allclose(
        curve.excess_mass, np.asarray(curve.mass_above) - t * np.asarray(curve.volume_above), atol=1.0e-10
    )


def test_tied_boundary_zero_bandwidth_and_insufficient_neighbours_are_explicit():
    x = np.zeros((7, 3))
    x[:, 0] = [0, 0, 0, 1, -1, 2, -2]
    v = np.zeros_like(x)
    m = np.arange(1, 8)
    with np.errstate(all="raise"):
        for kernel in ("tophat", "epanechnikov"):
            got = phase_space_density(x, v, m, metric=(1, 1), k=3, kernel=kernel)
            # The neighbour at radius one is outside. Only the other two
            # coincident particles contribute to the first particle's estimate.
            np.testing.assert_allclose(got.f[0], 5 * (4 if kernel == "epanechnikov" else 1) * 6 / np.pi**3)
            bad = phase_space_density(x, v, m, metric=(1, 1), k=2, kernel=kernel)
            assert np.isnan(bad.f[:3]).all()
            assert bad.distribution([0, 1]).unresolved_mass >= 6
            assert bad.valid.tolist() == np.isfinite(np.asarray(bad.f)).tolist()
        for sel in (slice(0, 0), slice(0, 5), slice(None)):
            d = phase_space_density(x[sel], v[sel], m[sel], k=10)
            assert len(d.f) == len(x[sel]) and not d.valid.any()
            curve = d.distribution()
            assert curve.resolved_mass == 0 and curve.unresolved_mass == m[sel].sum()


def test_tiny_thresholds_keep_excess_bounded_by_the_same_resolved_mass():
    # Accumulating repeated fractional weights in bins can round upwards
    # compared to the pairwise sum used for the resolved mass.
    f = np.ones(10000)
    m = np.full(len(f), 0.1)
    for first in (0.0, 1e-24):
        t = np.array([first, 1e-22, 1e-17, 1e-12, 1e-9, 1.0])
        curve = phase_space_distribution(f, m, t)
        assert (curve.mass_above[:-1] == curve.resolved_mass).all()
        assert (curve.excess_mass <= curve.mass_above).all()
        assert (np.diff(curve.excess_mass) <= 0).all()
        np.testing.assert_allclose(curve.excess_mass, m.sum() * (1 - t), rtol=2e-15)


def test_volume_tail_identifies_an_isolated_particle_without_trimming_its_weight():
    f = np.array([1e-9, 1, 2, 2, 10, np.nan])
    m = np.array([1, 6, 10, 9, 20, 200])
    t = np.array([0, 1e-9, 1, 1.5, 2, 10, 12])
    curve = phase_space_distribution(f, m, t)
    for j, cut in enumerate(t):
        vol = m[f > cut] / f[f > cut]
        if len(vol):
            assert curve.max_volume_fraction[j] == pytest.approx(vol.max() / vol.sum())
        else:
            assert np.isnan(curve.max_volume_fraction[j])
    assert curve.max_volume_fraction[0] > 0.9999999
    assert curve.volume_above[0] == pytest.approx(1e9 + 17.5)
    assert curve.excess_mass[0] == 46
    assert np.isnan(phase_space_distribution([np.nan], [1], [0]).max_volume_fraction[0])


def test_invalid_or_missing_units_and_particle_fields_are_not_silently_reinterpreted():
    x, v = np.random.default_rng(11).normal(size=(2, 8, 3))
    m = np.ones(8)
    for bad in (m[:-1], -m, 0 * m, m * np.inf, np.ma.array(m, mask=True), m.astype(complex)):
        with pytest.raises(ValueError):
            phase_space_density(x, v, bad, k=3)
    with pytest.raises(ValueError, match="shape"):
        phase_space_density(x, v[:-1], m)
    with pytest.raises((UnitsException, ValueError)):
        phase_space_density(x, SimArray(v, "kpc"), m)
    with pytest.raises(ValueError, match="units"):
        PhaseSpaceDensity(k=3)(pynbody.new(star=8))
    with pytest.raises(ValueError):
        phase_space_density(x, v, m, query=(x[:1], v[:2]))


@pytest.mark.parametrize(
    "config",
    [
        {"k": 1},
        {"k": True},
        {"leaf_size": 0},
        {"workers": -1},
        {"batch_size": False},
        {"metric": "local"},
        {"metric": (1, 0)},
        {"metric": (1, np.inf)},
        {"kernel": "cubic"},
    ],
)
def test_invalid_plans(config):
    with pytest.raises(ValueError):
        PhaseSpaceDensity(**config)


@pytest.mark.parametrize("thresholds", [[0, 0], [3, 2], [-1, 2], [], [np.nan], [np.inf], [[0, 1]]])
def test_thresholds_are_physical_increasing_and_replayable(thresholds):
    with pytest.raises(ValueError):
        PhaseSpaceDistribution(thresholds, source=PhaseSpaceDensity())
    with pytest.raises(ValueError):
        phase_space_distribution([1], [1], thresholds)


def test_unit_scales_and_detached_row_selection():
    x, v = np.random.default_rng(9).normal(size=(2, 100, 3))
    m = np.ones(100)
    plan = PhaseSpaceDensity(metric=("500 pc", "2000 m s^-1"))
    assert plan.signature_key == PhaseSpaceDensity(metric=(0.5, 2.0)).signature_key
    assert CalculatorBase.from_key(plan.signature_key).metric == (0.5, 2.0)
    data = phase_space_density(x, v, m)
    mask = np.arange(100) % 2 == 0
    row = data.distribution([0, 0.01, 1], rows=mask)
    assert row.resolved_mass == 50
    np.testing.assert_allclose(
        row.excess_mass, phase_space_distribution(data.f[mask], m[mask], [0, 0.01, 1]).excess_mass
    )
    with pytest.raises(ValueError, match="duplicate"):
        data.distribution([0], rows=[1, 1])


def test_a_constant_subspace_has_no_data_driven_scale_even_with_a_nonzero_offset():
    x = np.random.default_rng(7).normal(size=(60, 3))
    v = np.full_like(x, 0.1)
    m = np.ones(len(x))
    assert not phase_space_density(x, v, m).valid.any()
    assert phase_space_density(x, v, m, metric=(1, 1)).valid.all()


def test_overflowing_coordinate_distances_are_rejected_before_gathering_rows():
    x = np.random.default_rng(7).normal(size=(60, 3))
    v = np.full_like(x, 0.1)
    q = (np.array([[1e200, 0.0, 0.0]]), v[:1])
    with pytest.raises(ValueError, match="range|overflow"):
        phase_space_density(x, v, np.ones(len(x)), metric=(1, 1), query=q)


def test_fixed_metric_support_is_invariant_under_independent_frame_rotations():
    rng = np.random.default_rng(51)
    x, v = rng.normal(size=(2, 130, 3))
    r, s = (np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2))
    got = phase_space_density(x @ r + 15, v @ s - 35, np.ones(len(x)), metric=(2, 3))
    truth = phase_space_density(x, v, np.ones(len(x)), metric=(2, 3))
    np.testing.assert_allclose(got.f, truth.f, rtol=1e-12)
    np.testing.assert_allclose(got.neff, truth.neff, rtol=1e-12)
