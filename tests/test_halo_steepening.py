"""Independent shell and density controls for a measured slope minimum."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.filters import FamilyFilter


def _model(r):
    inner = 3.2e5 * np.exp(-2 / 0.18 * ((r / 20) ** 0.18 - 1) - ((r / 110) ** 3 - (20 / 110) ** 3) / 3)
    return inner + 100 * (r / 100) ** -1.45 + 12


def _slope(r):
    # The reference differentiates the continuous total density numerically.
    return (np.log(_model(r * np.exp(1e-5))) - np.log(_model(r * np.exp(-1e-5)))) / 2e-5


REFERENCE = minimize_scalar(_slope, bounds=(70, 260), method="bounded").x


def _shells(*, density=_model, empty=(), count=180, comoving=False, scatter=False, edges=None):
    if edges is None:
        edges = np.geomspace(7, 440, 75)
    n = np.full(len(edges) - 1, count)
    n[list(empty)] = 0
    radii = np.repeat(np.sqrt(edges[1:] * edges[:-1]), n)
    mass = np.array(
        [4 * np.pi * quad(lambda r: r**2 * density(r), l, h)[0] for l, h in zip(edges[:-1], edges[1:], strict=True)]
    )
    weights = np.repeat(mass / count, n)
    if scatter:
        weights[::2] *= 0.5
        weights[1::2] *= 1.5
    sim = pynbody.new(dm=len(radii), star=1)
    sim.properties.update(a=0.4, h=0.8)
    pos = np.zeros((len(sim), 3))
    pos[:-1, 0], pos[-1, 0] = radii, 140
    sim["pos"] = SimArray(pos * (2 if comoving else 1), "kpc a h^-1" if comoving else "kpc")
    sim["mass"] = SimArray(np.r_[weights, 1e15] * (0.8 if comoving else 1), "Msol h^-1" if comoving else "Msol")
    return sim, Bin1D("r", edges=(edges * (2 if comoving else 1)).tolist())


def _portable(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


def test_slope_from_detached_columns_live_plan_and_replay():
    sim, shells = _shells(comoving=True, scatter=True)
    settings = {"search_kpc": (75, 255), "window": 9, "resamples": 48, "seed": 11}
    plan = shells.profile.post.density_steepening(**settings).filter(FamilyFilter("dm"))
    grid = shells(sim.dm)
    saved = _portable(grid.select("mass.density", "mass.disp", "measure", "count"))
    results = [
        grid.profile.post.density_steepening(**settings),
        saved.profile.post.density_steepening(**settings),
        _portable(plan(sim)),
        CalculatorBase.from_key(plan.signature_key)(sim),
    ]
    for result in results:
        assert result.status == "ok"
        assert float(result.radius.in_units("kpc")) == pytest.approx(REFERENCE, rel=0.015)
        assert result.slope == pytest.approx(_slope(REFERENCE), rel=0.02)
        np.testing.assert_allclose(result.effective_count, 180 / 1.25, rtol=1e-6)
        assert result.resample_success > 30
        assert result.interval[0] < result.interval[1]
        np.testing.assert_allclose(result.interval, results[0].interval)
        assert np.isnan(result.r_trunc)
        assert "coverage_unverified" in result.warnings
        assert not hasattr(result, "splashback_radius")


def test_truncated_fit_integrates_irregular_shells_and_separates_three_radii():
    x = np.linspace(0, 1, 45)
    sim, shells = _shells(edges=7 * np.exp(np.log(440 / 7) * (0.6 * x + 0.4 * x**2)))
    result = shells.profile.post.density_steepening(
        method="truncated", background=12, search_kpc=(75, 255), coverage_kpc=(7, 440), resamples=12, seed=6
    )(sim.dm)
    assert result.status == "ok"
    assert float(result.radius) == pytest.approx(REFERENCE, rel=3e-5)
    assert result.slope == pytest.approx(_slope(REFERENCE), rel=1e-5)
    assert float(result.r_trunc.in_units("pc")) == pytest.approx(110000, rel=1e-4)
    assert float(result.parameters["r_s"]) == pytest.approx(20, rel=1e-4)
    assert result.parameters["s"] == pytest.approx(1.45, rel=1e-4)
    assert result.resample_success >= 10
    assert "coverage_unverified" not in result.warnings
    assert result.rms_log_density < 1e-6
    np.testing.assert_allclose(result.model_density, result.density, rtol=1e-5)


@pytest.mark.parametrize("method", ["local", "truncated"])
def test_a_gap_inside_the_search_or_a_clipped_aperture_cannot_define_a_minimum(method):
    sim, shells = _shells(empty=(52,))
    op = shells.profile.post.density_steepening
    settings = {"search_kpc": (75, 255), "method": method, "background": 12}
    result = op(**settings)(sim.dm)
    assert result.status == "incomplete_coverage" and np.isnan(result.radius)
    assert not result.mask[52]
    full, shells = _shells()
    result = shells.profile.post.density_steepening(**settings, coverage_kpc=(1, 180))(full.dm)
    assert result.status == "incomplete_coverage" and np.isnan(result.radius)
    assert not result.mask[-1]


def test_power_law_endpoint_and_low_particle_count_are_non_detections():
    sim, shells = _shells(density=lambda r: 2e6 * r**-2.4)
    op = shells.profile.post.density_steepening
    result = op(search_kpc=(75, 255))(sim.dm)
    assert result.status == "no_minimum" and np.isnan(result.radius)
    sim, shells = _shells()
    result = shells.profile.post.density_steepening(search_kpc=(60, 110))(sim.dm)
    assert result.status == "edge_minimum" and np.isnan(result.radius)
    sparse, shells = _shells(count=4)
    result = shells.profile.post.density_steepening()(sparse.dm)
    assert result.status == "insufficient_data" and np.isnan(result.radius)


@pytest.mark.parametrize(
    "settings",
    [
        {"window": 4},
        {"window": True},
        {"min_effective": 0},
        {"background": -1},
        {"alpha": 0},
        {"beta": np.nan},
        {"method": "none"},
        {"coverage_kpc": (22, 12)},
        {"search_kpc": (0, 10)},
        {"resamples": -1},
        {"seed": True},
    ],
)
def test_bad_profile_requests_fail_before_reading_particles(settings):
    with pytest.raises(ValueError):
        Bin1D("r", edges=[1, 2]).profile.post.density_steepening(**settings)
    assert "density_steepening" not in dir(Bin1D("rxy", edges=[1, 2]).profile.post)


def test_a_power_law_fit_does_not_invent_a_truncation():
    sim, shells = _shells(density=lambda r: 2e6 * r**-2.4)
    result = shells.profile.post.density_steepening(method="truncated", search_kpc=(75, 255))(sim.dm)
    assert result.status == "unconstrained_fit"
    assert np.isnan(result.radius) and np.isnan(result.r_trunc)
    assert result.rms_log_density < 1e-6


def test_one_perturbation_cannot_define_a_sampling_interval():
    with pytest.raises(ValueError, match="resamples"):
        Bin1D("r", edges=[1, 2]).profile.post.density_steepening(resamples=1)


def test_saved_settings_reproduce_the_search_with_physical_limits():
    sim, shells = _shells()
    profile = shells(sim.dm).profile.select("mass.density", "count", "mass.disp", "measure")
    result = _portable(
        profile.post.density_steepening(
            window=11, search_kpc=[SimArray(75000.0, "pc"), 255], coverage_kpc=(7, 440), resamples=24, seed=23
        )
    )
    assert result.settings["search_kpc"] == pytest.approx((75, 255))
    assert result.settings["window"] == 11 and result.settings["resamples"] == 24
    replay = profile.post.density_steepening(**result.settings)
    np.testing.assert_allclose(result.interval, replay.interval)


def test_periodic_profile_uses_the_existing_reversible_frame():
    from pynbodyext.transforms import ShiftPosTo, WrapBox

    sim, shells = _shells()
    center = np.array([986.0, 23.0, 45.0])
    sim["pos"][:] = (np.asarray(sim["pos"]) + center) % 1000
    before = sim["pos"].copy()
    frame = ShiftPosTo(center).then(WrapBox(boxsize=1000.0, convention="center"))
    plan = shells.profile.post.density_steepening(search_kpc=(75, 255), coverage_kpc=(0, 440))
    measure = Pipeline({"slope": plan.filter(FamilyFilter("dm"))}).transform(frame)
    result = measure(sim)["slope"]
    assert result.status == "ok" and float(result.radius) == pytest.approx(REFERENCE, rel=0.015)
    np.testing.assert_allclose(sim["pos"], before, rtol=0, atol=1e-12)


def test_truncation_uncertainty_does_not_select_refits_by_slope_detection():
    sim, shells = _shells()
    profile = shells(sim.dm).profile.select("mass.density", "count", "mass.disp", "measure")
    fit = profile.post.density_steepening
    options = {"method": "truncated", "background": 12, "resamples": 32, "seed": 6}
    complete = fit(search_kpc=(75, 255), **options)
    clipped = _portable(fit(search_kpc=(75, 150), **options))
    assert clipped.status == "edge_minimum" and np.isnan(clipped.radius)
    assert clipped.resample_success == 0 and np.isnan(clipped.interval).all()
    assert float(clipped.r_trunc) == pytest.approx(110, rel=1e-4)
    assert np.isfinite(clipped.truncation_interval).all()
    assert clipped.truncation_success == complete.truncation_success >= 26
    np.testing.assert_allclose(clipped.truncation_interval, complete.truncation_interval)


@pytest.mark.parametrize("method", ["local", "truncated"])
def test_unit_roundoff_at_the_search_limits_does_not_require_an_extra_shell(method):
    sim, shells = _shells()
    profile = shells(sim.dm).profile.select("mass.density", "count", "mass.disp", "measure")
    if method == "truncated":
        coverage = (float(profile.lower[20]), float(profile.upper[-1]))
        start, end = coverage[0], 300
    else:
        coverage = (7, 440)
        radius = np.sqrt(np.asarray(profile.lower) * np.asarray(profile.upper))
        start, end = radius[4], radius[-5]
    options = {"method": method, "coverage_kpc": coverage, "background": 12}
    measure = profile.post.density_steepening
    baseline = measure(search_kpc=(start, end), **options)
    eps = np.finfo(float).eps
    rounded = measure(search_kpc=(start * (1 - eps), end * (1 + eps)), **options)
    assert baseline.status == rounded.status == "ok"
    assert float(rounded.radius) == pytest.approx(float(baseline.radius))
    gap = measure(search_kpc=(start * (1 - 1e-9), end), **options)
    assert gap.status == "incomplete_coverage" and np.isnan(gap.radius)


def test_effective_count_equality_does_not_break_a_contiguous_run():
    sim, shells = _shells(scatter=True, count=20)
    measure = shells(sim.dm).profile.post.density_steepening
    # Equal numbers with masses in a ratio of 1 to 3 give N_eff = 16.
    result = measure(min_effective=16, search_kpc=(75, 255))
    np.testing.assert_allclose(result.effective_count, 16, atol=1e-13, rtol=0)
    assert result.mask.all() and result.status == "ok"
    below = measure(min_effective=16.00001, search_kpc=(75, 255))
    assert not below.mask.any() and below.status == "insufficient_data"


@pytest.mark.parametrize("exponent", [2.4, 3.0, 3.5])
def test_uneven_shell_widths_do_not_turn_a_power_law_into_a_density_feature(exponent):
    widths = np.r_[np.ones(11), 5.0, np.ones(7)]
    edges = 7 * np.exp(np.cumsum(np.r_[0, widths]) / widths.sum() * np.log(440 / 7))
    sim, shells = _shells(edges=edges, density=lambda r: 2e6 * r**-exponent)
    result = shells.profile.post.density_steepening()(sim.dm)
    assert result.status == "no_minimum" and np.isnan(result.radius)
    np.testing.assert_allclose(result.log_slope[4:-4], -exponent, atol=1e-10, rtol=0)
