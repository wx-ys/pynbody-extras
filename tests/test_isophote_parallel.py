"""Check the isophote execution policy, sweep order and detector apertures."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pynbody
import pytest
from native_helpers import require_native

from pynbodyext.calculate import Bin1D, CalculatorBase, FitIsophotes
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.imaging.image import ImageData


def _plan():
    return (Bin1D("x", 0, 42, 42) @ Bin1D("y", 0, 32, 32))["mass.sum"].image


def test_thread_limits_do_not_split_scientific_recipes():
    plan = _plan()
    default = plan.fit_isophotes(8)
    assert default.version == 5 and "threads" not in default.settings
    assert default.signature_key == plan.fit_isophotes(8, threads=0).signature_key
    limited = plan.fit_isophotes(8, threads=np.int64(2))
    assert limited.signature_key == FitIsophotes(8, threads=2)(plan).signature_key
    assert default.signature_key == limited.signature_key == plan.fit_isophotes(8, threads=1).signature_key
    assert "threads" not in CalculatorBase.from_key(limited.signature_key).settings


def test_execution_limit_is_applied_and_cache_keeps_the_original_producer(monkeypatch):
    require_native()
    from pynbody.array import SimArray

    y, x = np.indices((32, 42))
    sim = pynbody.new(star=x.size)
    sim["pos"] = SimArray(np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5, np.zeros(x.size))), "kpc")
    sim["mass"] = SimArray(np.exp(-((x - 20)**2 + (y - 15)**2) / 48).ravel(), "Msol")
    source = _plan()
    settings = {"sma": 8, "x0": 20.5, "y0": 15.5, "fix_center": True, "fix_pa": True, "fix_eps": True}
    original = ImageData.fit_isophotes
    calls = []

    def observed(self, *args, **kwargs):
        calls.append(kwargs["threads"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ImageData, "fit_isophotes", observed)
    store = InMemoryResultStore()
    first = source.fit_isophotes(**settings, threads=1)
    other = source.fit_isophotes(**settings, threads=2)
    measured = first.run(sim, store=store)
    evidence = (("image.fit_isophotes", first.to_signature().hash, "threads", 1),)
    assert measured.provenance.execution_limits == evidence
    hit = other.run(sim, store=store)
    assert hit.from_store and hit.provenance.execution_limits == evidence
    refreshed = other.run(sim, store=store, reuse=False)
    assert refreshed.provenance.execution_limits[0][-1] == 2
    assert store.fetch(measured.store_ref).provenance.execution_limits == evidence
    assert measured.store_ref != refreshed.store_ref
    assert calls == [1, 2]
    _assert_same(measured.value, refreshed.value)


@pytest.mark.parametrize("threads", [-1, 0.25, None, True, np.bool_(False), 2**40, np.timedelta64(1, "s")])
def test_bad_thread_limits_fail_at_binding_and_measurement(threads):
    require_native()
    for fit in (_plan().fit_isophotes, ImageData(np.ones((12, 12))).fit_isophotes, FitIsophotes):
        with pytest.raises(ValueError, match="threads"):
            fit(threads=threads)


def _assert_same(serial, other):
    assert serial.keys() == other.keys()
    for name in serial.keys():
        np.testing.assert_array_equal(serial[name], other[name], err_msg=name)
    for a, b in zip(serial, other, strict=True):
        np.testing.assert_array_equal(a.sampled_coordinates(), b.sampled_coordinates())


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"method": "classic", "fix_center": True},
        {"method": "simultaneous", "sampling": "eccentric", "nclip": 2, "sclip": 2.8},
        {"fix_center": True, "fix_eps": True, "fix_pa": True, "eps": 0.38},
        {"fix_center": True, "fix_eps": True, "eps": 0.0},
        {"eps": 0.0, "maxit": 4, "minit": 2},
    ],
)
def test_threads_preserve_all_measurements_and_sample_order(options):
    require_native()
    y, x = np.ogrid[-119:120, -151:152]
    q = 0.995 if options.get("eps") == 0 else 0.75
    pixels = 50 * np.exp(-np.hypot(x - 0.17, (y + 0.34) / q) / 43)
    pixels[123:133, 177:185] = 1e3
    mask = ~((x < -16) & (y > -6) & (y < 1))
    image = ImageData(pixels)
    params = dict(sma=np.arange(5, 149, 4), sma0=45, mask=mask, **options)
    serial = image.fit_isophotes(**params, threads=1)
    assert np.any(serial.n_flag)
    for threads in (0, 2, 4):
        _assert_same(serial, image.fit_isophotes(**params, threads=threads))
    _assert_same(serial, FitIsophotes(**params, threads=4).apply(image))


def test_failed_seed_and_empty_rings_do_not_shift_parallel_samples():
    require_native()
    y, x = np.ogrid[-120:121, -120:121]
    r = np.hypot(x, y / 0.8)
    image = ImageData(np.where((r > 36) & (r < 44), np.nan, np.exp(-r / 32)))
    params = {"sma": [10, 22, 40, 55, 68, 95, 220], "sma0": 40}
    serial = image.fit_isophotes(**params, threads=1)
    assert serial.n_data[2] == serial.n_data[-1] == 0
    assert serial.valid[0] and serial.valid[3]
    _assert_same(serial, image.fit_isophotes(**params, threads=4))


def test_balanced_sweeps_and_single_ring_allow_concurrent_calls():
    require_native()
    y, x = np.ogrid[-128:129, -128:129]
    image = ImageData(np.exp(-np.hypot(x + 0.16, (y - 0.21) / 0.97) / 40))
    # The total circumferences on either side of the starting ring are comparable.
    params = {"sma": [30, 40, 50, 65, 78, 85, 100], "sma0": 78, "eps": 0.0}
    serial = image.fit_isophotes(**params, threads=1)
    large = image.fit_isophotes(85, threads=1)
    with ThreadPoolExecutor(max_workers=2) as executor:
        sweep = executor.submit(image.fit_isophotes, **params, threads=2)
        single = executor.submit(image.fit_isophotes, 85, threads=2)
        _assert_same(serial, sweep.result())
        _assert_same(large, single.result())


@pytest.mark.parametrize("eps,pa", [(0.0, 1.1), (0.5, 0.0), (0.62, 1.13), (0.95, 0.71)])
@pytest.mark.parametrize("irregular", [False, True])
def test_apertures_match_direct_membership_and_row_order(eps, pa, irregular):
    require_native()
    x = np.arange(-241, 241) + 0.5
    y = np.arange(-211, 211) + 0.5
    if irregular:
        x = x * (1 + 2.1e-6 * x**2)
        y = y * (1 + 1.2e-6 * y**2)
    pixels = np.random.default_rng(14).normal(size=(len(y) - 1, len(x) - 1))
    pixels[::19, ::23] = np.nan
    image = ImageData(pixels, x_edges=x, y_edges=y)
    x0, y0 = (19.5, -11.1) if irregular else (0.0, 0.0)
    profile = image.fit_isophotes(
        [65, 130, 195, 208], x0=x0, y0=y0, eps=eps, pa=pa, fix_eps=True, fix_pa=True, fix_center=True, threads=3
    )
    assert profile.valid.all()
    for ring in profile:
        dx = (image.x_centers[None, :] - x0) / ring.sma
        dy = (image.y_centers[:, None] - y0) / ring.sma
        c, s, q = np.cos(pa), np.sin(pa), 1 - eps
        tol = 8 * np.finfo(float).eps
        circle = (dx**2 + dy**2 <= 1 + tol) & np.isfinite(pixels)
        ellipse = circle & ((c * dx + s * dy) ** 2 + ((c * dy - s * dx) / q) ** 2 <= 1 + tol / q)
        if eps == 0:
            ellipse = circle
        for name, keep in (("c", circle), ("e", ellipse)):
            assert getattr(ring, "npix_" + name) == np.count_nonzero(keep)
            assert getattr(ring, "tflux_" + name) == np.cumsum(pixels[keep])[-1]
