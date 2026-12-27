"""Independent six-dimensional sums, physical units and portable calculator results."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    PhaseSpaceDensity,
    PhaseSpaceDistribution,
    phase_space_density,
    phase_space_distribution,
)

F = "Msol kpc^-3 km^-3 s^3"
V = "kpc^3 km^3 s^-3"


def cloud(n=181, seed=17):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)), 30 * rng.normal(size=(n, 3)), rng.uniform(0.2, 4.0, size=n)


def direct(x, v, m, probes, exclude, k, scales, kernel):
    volume, density, effective = [], [], []
    for a, b, skip in zip(*probes, exclude, strict=True):
        d2 = np.square((x - a) / scales[0]).sum(axis=1) + np.square((v - b) / scales[1]).sum(axis=1)
        if skip is not None:
            d2[skip] = np.inf
        h2 = sorted(d2)[k - 1]
        inside = d2 < h2
        w = m[inside].copy()
        if kernel == "epanechnikov":
            w *= 4 * (1 - d2[inside] / h2)
        volume.append(np.pi**3 / 6 * h2**3 * (scales[0] * scales[1]) ** 3)
        density.append(w.sum() / volume[-1])
        effective.append(w.sum() ** 2 / np.dot(w, w))
    return density, effective, volume


@pytest.mark.parametrize("kernel", ["epanechnikov", "tophat"])
@pytest.mark.parametrize("external", [True, False])
def test_exact_six_dimensional_normalization_self_exclusion_and_mass_weighting(kernel, external):
    x, v, m = cloud()
    scales = (2.1, 47.2)
    probes = (x[:21], v[:21]) if external else (x, v)
    skip = [None] * 21 if external else range(len(m))
    expected = direct(x, v, m, probes, skip, 13, scales, kernel)
    got = phase_space_density(
        x, v, m, k=13, metric=scales, kernel=kernel, query=probes if external else None, batch_size=7
    )
    assert got.f.units == Unit(F) and got.support_volume.units == Unit(V)
    assert got.valid.all() and (got.neff <= 12 + 1e-12).all()
    for observed, wanted in zip((got.f, got.neff, got.support_volume), expected, strict=True):
        np.testing.assert_allclose(observed, wanted, rtol=1e-12)
    if external:
        assert got.mass is None
        with pytest.raises(ValueError, match="mass|probe"):
            got.distribution()
    else:
        np.testing.assert_array_equal(got.mass, m)


@pytest.mark.parametrize("metric", ["adaptive", "block", "global"])
def test_volume_jacobian_permutation_batch_and_unit_invariance(metric):
    x, v, m = cloud(1103)
    options = {"k": 20, "metric": metric, "leaf_size": 96}
    first = phase_space_density(x, v, m, **options)
    order = np.random.default_rng(4).permutation(len(m))
    moved = phase_space_density(5 * x[order] + 10, 0.4 * v[order] - 27, 7 * m[order], **options, batch_size=15)
    np.testing.assert_allclose(moved.f, first.f[order] * 7 / 8, rtol=2e-12)
    np.testing.assert_allclose(moved.support_volume, first.support_volume[order] * 8, rtol=2e-12)
    np.testing.assert_allclose(moved.neff, first.neff[order], rtol=2e-12)
    converted = phase_space_density(SimArray(1000 * x, "pc"), SimArray(1000 * v, "m s^-1"), m, **options)
    np.testing.assert_allclose(converted.f, first.f, rtol=2e-12)
    if metric == "adaptive":
        assert (first.axis_ratio > 1).all()
    if metric != "global":
        assert np.ptp(first.velocity_width / np.asarray(first.position_width)) > 0


def test_strict_upper_tails_equal_density_and_high_threshold_stability():
    f = np.array([0.25, 0.25, 1, 3, 7.0, 7.0, np.nan])
    mass = np.array([3, 9, 1e23, 2, 10, 12, 5])
    t = np.array([0, 0.25, 1, 2.8, 3, np.nextafter(7.0, 0.0), 7, 12])
    curve = phase_space_distribution(f, mass, t)
    assert curve.thresholds.units == Unit(F)
    assert curve.excess_mass.units == curve.mass_above.units == Unit("Msol")
    assert curve.volume_above.units == Unit(V)
    assert float(curve.unresolved_mass) == 5
    for i, threshold in enumerate(t):
        mask = f > threshold
        assert curve.count_above[i] == mask.sum()
        np.testing.assert_allclose(curve.mass_above[i], mass[mask].sum())
        np.testing.assert_allclose(curve.volume_above[i], (mass[mask] / f[mask]).sum())
        expected = np.sum(mass[mask] * ((f[mask] - threshold) / f[mask]))
        np.testing.assert_allclose(curve.excess_mass[i], expected, rtol=1e-14)
    assert curve.bin_mass[0] == 12 and curve.bin_mass[-1] == 0
    assert curve.bin_volume[0] == 48 and curve.bin_volume[-1] == 0
    assert curve.excess_mass[-3] > 0
    assert np.all(np.diff(curve.excess_mass) <= 0)


def test_distribution_units_and_zero_excess_at_maximum():
    f = SimArray([1.0, 3.0, 4.0], F)
    m = SimArray([1.0, 2.0, 5.0], "Msol")
    t = SimArray([0.0, 1.0, 4.0], F)
    curve = phase_space_distribution(f.in_units("Msol pc^-3 km^-3 s^3"), m.in_units("kg"), t)
    np.testing.assert_allclose(curve.excess_mass, [8, 4 / 3 + 15 / 4, 0], atol=1e-13)
    auto = phase_space_distribution(f, m)
    assert auto.thresholds[0] == 0 and auto.thresholds[-1] == 4
    assert auto.excess_mass[0] == 8 and auto.excess_mass[-1] == 0


def test_selection_units_pipeline_shared_dag_and_replay(monkeypatch):
    x, v, m = cloud(100)
    sim = pynbody.new(star=100, dm=2)
    sim.star["pos"] = SimArray(x, "kpc a h^-1")
    sim.star["vel"] = SimArray(v, "km s^-1")
    sim.star["mass"] = SimArray(m, "Msol h^-1")
    sim.properties.update(a=0.5, h=0.25)
    t = np.geomspace(1e-10, 1, 40)
    density = PhaseSpaceDensity(k=17, leaf_size=64).filter(FamilyFilter("star"))
    reduction = PhaseSpaceDistribution(t, source=density)
    t[:] = 0
    calls = []
    original = PhaseSpaceDensity.calculate

    def spy(self, *args):
        calls.append(self)
        return original(self, *args)

    monkeypatch.setattr(PhaseSpaceDensity, "calculate", spy)
    calc = Pipeline({"data": density, "curve": reduction})
    saved = InMemoryResultStore()
    result = calc.run(sim, store=saved)
    replay = CalculatorBase.from_key(calc.signature_key).run(sim, store=saved)
    assert replay.from_store and len(calls) == 1
    data = replay.value["data"]
    expected = phase_space_density(2 * x, v, 4 * m, k=17, leaf_size=64)
    np.testing.assert_allclose(data.f, expected.f, rtol=1e-6)
    assert len(data.mass) == 100
    grid = np.geomspace(1e-10, 1, 40)
    np.testing.assert_allclose(replay.value["curve"].thresholds, grid)
    np.testing.assert_allclose(result.value["curve"].excess_mass, data.distribution(grid).excess_mass)
    np.testing.assert_array_equal(sim.star["pos"], x)
