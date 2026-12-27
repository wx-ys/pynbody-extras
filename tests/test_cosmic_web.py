"""Analytic and replay contracts for periodic cosmic web measurements."""

import doctest
import inspect

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import (
    GridSample,
    ParticleDeposit,
    TidalAnisotropy,
    TWeb,
    VWeb,
    power_spectrum,
    read_product,
    sample_grid,
    t_web,
    tidal_anisotropy,
    v_web,
    write_product,
)


def _grid(values, *, box=(12, 10, 14), axes="xyz", field="density"):
    """Permute the grid while leaving vector components in physical xyz order."""
    order = tuple("xyz".index(name) for name in axes)
    edges = tuple(SimArray(1000 * np.linspace(-1, box[i] - 1, values.shape[i] + 1), "pc") for i in order)
    return {
        "axes": tuple(axes),
        "edges": edges,
        "periodic": True,
        field: values.transpose(order + tuple(range(3, values.ndim))),
    }


def _wave():
    shape = (9, 10, 11)
    xyz = np.moveaxis(np.indices(shape), 0, -1)
    m = np.array([1, -2, 3])
    k = 2 * np.pi * m / [12, 10, 14]
    phase = 2 * np.pi * (xyz @ (m / shape))
    return k, phase


def test_oblique_tide_gaussian_trace_direction_and_alpha():
    k, phase = _wave()
    rho = SimArray(7 * (1 + 0.4 * np.cos(phase)), "Msol pc^-3")
    original = rho.copy()
    grid = _grid(rho, axes="zxy")
    t = t_web(
        grid,
        full_box_size=[12, 10, 14],
        smoothing="500 pc",
        threshold=0.1,
        return_tensor=True,
        return_eigenvectors=True,
    )
    delta = (0.4 * np.exp(-0.5 * (k @ k) * 0.5**2) * np.cos(phase)).transpose(2, 0, 1)
    expected = delta[..., None, None] * np.outer(k, k) / (k @ k)
    assert t["axes"] == ("z", "x", "y") and t["periodic"] is True
    assert t["method"] == "t_web" and t["threshold"] == 0.1
    assert float(t["smoothing"].in_units("kpc")) == pytest.approx(0.5)
    np.testing.assert_allclose(t["full_box_size"].in_units("kpc"), [12, 10, 14])
    np.testing.assert_allclose(t["edges"][0].in_units("kpc"), np.linspace(-1, 13, 12))
    np.testing.assert_allclose(t["tensor"], expected, atol=1e-14)
    np.testing.assert_allclose(t["eigenvalues"].sum(-1), delta, atol=1e-14)
    assert np.all(np.diff(t["eigenvalues"], axis=-1) <= 0)
    u = t["eigenvectors"]
    np.testing.assert_allclose(t["tensor"] @ u, u * t["eigenvalues"][..., None, :], atol=1e-14)
    np.testing.assert_allclose(u.swapaxes(-1, -2) @ u, np.broadcast_to(np.eye(3), u.shape), atol=1e-14)
    assert t["web_type"].dtype == np.uint8
    np.testing.assert_array_equal(t["web_type"], delta > 0.1)
    a = tidal_anisotropy(t)
    np.testing.assert_allclose(a["delta"], delta, atol=1e-14)
    np.testing.assert_allclose(a["q2"], delta**2, atol=1e-14)
    np.testing.assert_allclose(a["alpha"], abs(delta) / (1 + delta), atol=1e-14)
    np.testing.assert_array_equal(rho, original)


def test_peculiar_shear_sign_normalization_transverse_terms_and_bulk():
    k, phase = _wave()
    amplitude = np.array([-0.3, 0.2, 0.15])
    velocity = np.sin(phase)[..., None] * amplitude
    grid = _grid(SimArray(1000 * (velocity + [3, 4, 5]), "m s^-1"), axes="yzx", field="values")
    v = v_web(
        grid,
        full_box_size=(12, 10, 14),
        smoothing=0.3,
        threshold=0.4,
        hubble="0.07 km s^-1 kpc^-1",
        return_tensor=True,
        return_eigenvectors=True,
    )
    factor = -np.cos(phase).transpose(1, 2, 0) * np.exp(-0.5 * (k @ k) * 0.3**2) / 0.07
    shear = factor[..., None, None] * (np.outer(k, amplitude) + np.outer(amplitude, k)) / 2
    assert v["method"] == "v_web"
    assert float(v["hubble"].in_units("km s^-1 Mpc^-1")) == pytest.approx(70)
    np.testing.assert_allclose(v["tensor"], shear, atol=1e-12)
    np.testing.assert_allclose(v["eigenvalues"].sum(-1), factor * (k @ amplitude), atol=1e-12)
    np.testing.assert_array_equal(v["web_type"], (np.linalg.eigvalsh(shear) > 0.4).sum(-1))
    with pytest.raises(ValueError, match="T-web"):
        tidal_anisotropy(v)


def test_four_environments_ties_and_uniform_fields():
    xyz = np.indices((8, 8, 8))
    rho = 1 + 0.2 * np.cos(np.pi * xyz / 4).sum(0)
    kw = {"full_box_size": 8, "smoothing": 0, "threshold": 0.1}
    t = t_web(_grid(rho, box=(8,) * 3), **kw)
    assert "tensor" not in t and "eigenvectors" not in t
    np.testing.assert_array_equal(t["web_type"][::4, ::4, ::4], 3 - np.indices((2, 2, 2)).sum(0))
    np.testing.assert_allclose(abs(t["eigenvalues"][::4, ::4, ::4]), 0.2)
    alpha = tidal_anisotropy(t)["alpha"]
    assert alpha[0, 0, 0] == pytest.approx(0)
    assert alpha[0, 0, 4] == pytest.approx(0.4 / 1.2)
    uniform = _grid(np.ones_like(rho), box=(8,) * 3)
    constant = t_web(uniform, full_box_size=8, smoothing=0, threshold=0)
    np.testing.assert_array_equal(constant["eigenvalues"], 0)
    np.testing.assert_array_equal(constant["web_type"], 0)
    np.testing.assert_array_equal(tidal_anisotropy(constant)["alpha"], 0)


def test_zero_threshold_does_not_count_roundoff_in_a_rank_one_wave():
    i, j, k = np.indices((7, 7, 7))
    signal = np.cos(2 * np.pi * (i + 2 * j - 2 * k) / 7)
    grid = _grid(1 + 0.4 * signal)
    t = t_web(grid, full_box_size=[12, 10, 14], smoothing=0, threshold=0)
    np.testing.assert_array_equal(t["web_type"], signal > 0)
    np.testing.assert_array_equal(t["web_type"], (t["eigenvalues"] > 0).sum(-1))


def test_resolution_of_weak_shear_and_strict_positive_tie():
    i, _, _ = np.indices((8, 8, 8))
    grid = _grid(np.sin(np.pi * i / 4)[..., None] * [-1e-17, 0, 0], box=(8,) * 3, field="values")
    kw = {"full_box_size": 8, "smoothing": 0, "hubble": 1000}
    v = v_web(grid, threshold=0, **kw)
    assert v["web_type"][0, 0, 0] == 1
    peak = v["eigenvalues"].max()
    assert peak > 0
    assert not v_web(grid, threshold=peak, **kw)["web_type"].any()
    assert v_web(grid, threshold=np.nextafter(peak, 0), **kw)["web_type"].any()


def test_particle_deposit_recipe_portable_results_and_halo_sampling():
    x = np.indices((6, 6, 6)).reshape(3, -1).T
    sim = pynbody.new(dm=len(x))
    sim["pos"] = SimArray(x + 0.5, "kpc")
    sim["mass"] = SimArray(10 + np.cos(np.pi * x[:, 0] / 3), "Msol")
    sim["vel"] = SimArray(-np.sin(np.pi * x / 3), "km s^-1")
    z, xbin, y = (Bin1D(name, edges=np.arange(7)) for name in "zxy")
    bins = z @ xbin @ y
    mass = ParticleDeposit(bins, periodic=True)
    vel = ParticleDeposit(bins, "vel", weight_field="mass", periodic=True)
    config = {"full_box_size": 6, "smoothing": 0.5, "threshold": 0.05}
    t = TWeb(source=mass, **config)
    v = VWeb(source=vel, hubble=70, **config)
    a = TidalAnisotropy(source=t)
    assert t.signature_key != TWeb(source=mass, **(config | {"smoothing": 0.6})).signature_key
    assert a.signature_key != TidalAnisotropy(source=TWeb(source=mass, **(config | {"threshold": 0.1}))).signature_key
    assert v.signature_key != VWeb(source=vel, hubble=71, **config).signature_key
    points = [[0.5, 0.5, 0.5], [0.5, 6.5, 0.5], [0.5, 3.5, 0.5]]
    sample = GridSample(points, "web_type", method="ngp", source=t)
    pipeline = Pipeline({"t": t, "v": v, "a": a, "labels": sample})
    restored = CalculatorBase.from_key(pipeline.signature_key)
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(restored(sim)))
    np.testing.assert_array_equal(result["labels"], [1, 1, 0])
    np.testing.assert_allclose(result["t"]["eigenvalues"], t_web(mass(sim), **config)["eigenvalues"])
    np.testing.assert_allclose(result["v"]["eigenvalues"], v_web(vel(sim), hubble=70, **config)["eigenvalues"])
    np.testing.assert_allclose(result["a"]["alpha"], tidal_anisotropy(result["t"])["alpha"])
    assert result["v"]["web_type"][0, 0, 0] == 3
    assert result["v"]["web_type"][3, 3, 3] == 0
    np.testing.assert_allclose(sample_grid(result["a"], points, "alpha")[:2], result["a"]["alpha"][0, 0, 0])


def test_cutouts_are_rejected_before_transform(tmp_path, monkeypatch):
    grid = _grid(np.ones((5, 6, 7)))
    path = tmp_path / "mass.h5"
    write_product(grid, path, field="density")
    subvolume = read_product(path, region=(slice(None), slice(1, 5), slice(None)))
    assert subvolume["periodic"] is False
    monkeypatch.setattr(np.fft, "rfftn", lambda *args, **kwargs: pytest.fail("FFT on a cutout"))
    for bad in (subvolume, dict(grid, periodic="yes"), dict(grid, periodic=False), dict(subvolume, periodic=True)):
        with pytest.raises(ValueError, match="periodic|box"):
            t_web(bad, full_box_size=(12, 10, 14), smoothing=1, threshold=0.2)
    grid.pop("periodic")
    with pytest.raises(ValueError, match="periodic"):
        t_web(grid, full_box_size=(12, 10, 14), smoothing=1, threshold=0.2)


@pytest.mark.parametrize("axes", ["xyz", "yzx", "zxy"])
def test_nyquist_sign_averaging_preserves_trace_and_cancels_odd_factors(axes):
    # The x and z waves lie exactly on even-axis Nyquist planes. Each
    # derivative odd in x or z must vanish, but the diagonal tides remain.
    x, y, z = np.indices((6, 5, 8))
    phase = 2 * np.pi * y / 5
    sign = (-1.0) ** (x + z)
    wave = sign * np.cos(phase)
    order = tuple("xyz".index(name) for name in axes)
    k = 2 * np.pi * np.array([3 / 12, 1 / 10, 4 / 14])
    kw = {"full_box_size": [12, 10, 14], "smoothing": 0, "threshold": 0, "return_tensor": True}
    t = t_web(_grid(1 + 0.5 * wave, axes=axes), **kw)
    expected = 0.5 * wave.transpose(order)[..., None, None] * np.diag(k**2) / (k @ k)
    np.testing.assert_allclose(t["tensor"], expected, atol=1e-14)
    vel = wave[..., None] * np.array([1, 1, 0])
    v = v_web(_grid(vel, axes=axes, field="values"), hubble=1000, **kw)
    d = (k[1] * sign * np.sin(phase)).transpose(order)
    expected = d[..., None, None] * np.array([[0, 0.5, 0], [0.5, 1, 0], [0, 0, 0]])
    np.testing.assert_allclose(v["tensor"], expected, atol=1e-14)


def test_symmetric_shear_keeps_transverse_shear_and_removes_local_rotation():
    i, j, _ = np.indices((8, 8, 8))
    vel = np.zeros((8, 8, 8, 3))
    vel[..., 0] = np.sin(np.pi * j / 4)
    kw = {"full_box_size": 8, "smoothing": 0, "threshold": 0.1, "hubble": 1000, "return_tensor": True}
    v = v_web(_grid(vel, box=(8,) * 3, field="values"), **kw)
    np.testing.assert_allclose(v["eigenvalues"][0, 0, 0], [np.pi / 8, 0, -np.pi / 8], atol=1e-14)
    np.testing.assert_allclose(v["eigenvalues"].sum(-1), 0, atol=1e-14)
    vel[..., 1] = -np.sin(np.pi * i / 4)
    v = v_web(_grid(vel, box=(8,) * 3, field="values"), **kw)
    np.testing.assert_allclose(v["tensor"][0, 0, 0], 0, atol=1e-14)


def test_random_fields_compact_blocks_equal_full_on_permuted_odd_grid(monkeypatch):
    from pynbodyext.kernels import cosmic_web

    rng = np.random.default_rng(2026)
    shape = (5, 8, 7)
    rho = rng.uniform(size=shape)
    vel = rng.normal(size=(*shape, 3))
    monkeypatch.setattr(cosmic_web, "_BLOCK", 27)
    for f, values, field, options in ((t_web, rho, "rho", {}), (v_web, vel, "velocity", {"hubble": 71})):
        kw = dict(full_box_size=[12, 10, 14], smoothing=0.75, threshold=0.15, field=field, **options)
        compact = f(_grid(values, field=field), **kw)
        full = f(_grid(values, field=field, axes="yxz"), return_tensor=True, **kw)
        with_axes = f(_grid(values, field=field), return_eigenvectors=True, **kw)
        np.testing.assert_allclose(compact["eigenvalues"], full["eigenvalues"].swapaxes(0, 1), atol=1e-13)
        np.testing.assert_array_equal(compact["web_type"], with_axes["web_type"])
        vec = with_axes["eigenvectors"]
        rebuilt = (vec * with_axes["eigenvalues"][..., None, :]) @ vec.swapaxes(-1, -2)
        np.testing.assert_allclose(rebuilt, full["tensor"].swapaxes(0, 1), atol=1e-13)


def test_anisotropy_is_rotation_invariant_and_undefined_in_vacuum():
    eig = np.array([[1, 2, 3], [1, 1, 1], [0, 0, -1], [0, -1, -1]])
    a = tidal_anisotropy(eig)
    np.testing.assert_allclose(a["q2"], [3, 0, 1, 1])
    np.testing.assert_allclose(a["alpha"], [np.sqrt(3) / 7, 0, np.nan, np.nan])
    np.testing.assert_allclose(tidal_anisotropy(eig[:, ::-1])["alpha"], a["alpha"])
    rho = np.zeros((7, 8, 9))
    rho[2, 3, 4] = 1
    t = t_web(_grid(rho), full_box_size=[12, 10, 14], smoothing=0, threshold=0.2)
    result = tidal_anisotropy(t)
    np.testing.assert_array_equal(np.isnan(result["alpha"]), rho == 0)
    for bad in (np.ones((3, 2)), np.ones(4), [0, 1, np.nan], [0, 1, 1j], np.ma.masked_all(3)):
        with pytest.raises(ValueError):
            tidal_anisotropy(bad)
    with pytest.raises(UnitsException):
        tidal_anisotropy(SimArray(eig, "km s^-1"))


@pytest.mark.parametrize("bad", [0, -1, [12, 10], [12, 0, 14], np.inf, True])
def test_invalid_box_sizes(bad):
    with pytest.raises(ValueError):
        t_web(_grid(np.ones((3, 3, 3))), full_box_size=bad, smoothing=1, threshold=0.1)


def test_reject_invalid_physical_data_and_options():
    rho = np.ones((3, 3, 3))
    grid = _grid(rho)
    kw = {"full_box_size": (12, 10, 14), "smoothing": 0, "threshold": 0.1}
    for values in (
        -rho,
        0 * rho,
        rho[:, :-1],
        rho[..., None],
        np.ma.masked_all(rho.shape),
        rho * np.nan,
        rho * np.inf,
        rho * 1j,
    ):
        with pytest.raises(ValueError):
            t_web(dict(grid, density=values), **kw)
    with pytest.raises(UnitsException):
        t_web(dict(grid, density=SimArray(rho, "K")), **kw)
    with pytest.raises(UnitsException):
        t_web(grid, **(kw | {"smoothing": "5 km s^-1"}))
    with pytest.raises(ValueError, match="uniform"):
        t_web(dict(grid, edges=([0, 1, 3, 12], *grid["edges"][1:])), **kw)
    with pytest.raises(ValueError, match="spatial"):
        t_web(dict(grid, axes=("x", "y", "velocity"), edges=([0, 12], [0, 10], [0, 14])), **kw)
    for options in (
        {"smoothing": -1},
        {"smoothing": np.nan},
        {"smoothing": True},
        {"threshold": np.inf},
        {"threshold": True},
        {"return_tensor": 1},
        {"return_eigenvectors": "yes"},
        {"field": "absent"},
    ):
        with pytest.raises(ValueError):
            t_web(grid, **(kw | options))
    vel = np.ones((*rho.shape, 3))
    vg = _grid(vel, field="values")
    for bad in (
        {"periodic": False},
        {"values": vel * 1j},
        {"values": vel * np.nan},
        {"values": vel[..., 0]},
        {"weight": rho * 0},
        {"weight": -rho},
        {"cell_measure": rho},
    ):
        with pytest.raises(ValueError):
            v_web(vg | bad, hubble=70, **kw)
    for bad_rate in [0, -30, np.nan, False]:
        with pytest.raises(ValueError):
            v_web(vg, hubble=bad_rate, **kw)
    with pytest.raises(UnitsException):
        v_web(vg, hubble="70 km s^-1", **kw)
    with pytest.raises(UnitsException):
        v_web(dict(vg, values=SimArray(vel, "K")), hubble=70, **kw)


def _uniform_box():
    coords = np.indices((6, 6, 6)).reshape(3, -1).T
    sim = pynbody.new(dm=len(coords))
    sim["pos"] = SimArray(coords + 0.5, "kpc")
    sim["mass"] = SimArray(np.ones(len(coords)), "Msol")
    sim["vel"] = SimArray(np.tile([10, 2, -4], (len(coords), 1)), "km s^-1")
    x, y, z = [Bin1D(axis, edges=np.arange(7)) for axis in "xyz"]
    return sim, x @ y @ z


def test_one_velocity_deposition_supplies_both_fields_and_anisotropy(monkeypatch):
    sim, bins = _uniform_box()
    sim["mass"][:] = np.linspace(1, 10, len(sim))
    sim["vel"][:] = np.asarray(sim["pos"]) ** 2
    sim["pos"][:] += 0.23
    deposit = ParticleDeposit(bins, "vel", periodic=True, weight_field="mass")
    settings = {"full_box_size": 6, "smoothing": 0.5, "threshold": 0.05}
    control = t_web(ParticleDeposit(bins, periodic=True)(sim), **settings)
    tide = TWeb(source=deposit, field="weight", **settings)
    shear = VWeb(source=deposit, hubble=70, **settings)
    plan = Pipeline({"t": tide, "v": shear, "a": TidalAnisotropy(source=tide)})
    calls = []
    original = ParticleDeposit.calculate

    def counted(self, sim, params=None):
        calls.append(self.field)
        return original(self, sim, params)

    monkeypatch.setattr(ParticleDeposit, "calculate", counted)
    measured = CalculatorBase.from_key(plan.signature_key)(sim)
    assert calls == ["vel"]
    np.testing.assert_allclose(measured["t"]["eigenvalues"], control["eigenvalues"], atol=1e-14)
    np.testing.assert_allclose(measured["a"]["alpha"], tidal_anisotropy(control)["alpha"], atol=1e-14)
    np.testing.assert_array_equal(measured["v"]["web_type"], v_web(deposit(sim), hubble=70, **settings)["web_type"])


def test_canonical_settings_survive_mutation_and_one_fft_serves_both_outputs(monkeypatch):
    sim, bins = _uniform_box()
    lengths = SimArray([6000, 6000, 6000], "pc")
    radius = SimArray(500.0, "pc")
    mass = ParticleDeposit(bins, periodic=True)
    t = TWeb(lengths, radius, 0.2, source=mass)
    lengths[:] = 10
    radius[...] = 2
    assert t.signature_key == TWeb(6, 0.5, 0.2, source=mass).signature_key
    assert t.signature_key != TWeb(6, 0.5, 0.2, source=mass, return_tensor=True).signature_key
    assert t.signature_key != TWeb(6, 0.5, 0.2, source=mass, return_eigenvectors=True).signature_key
    fft = np.fft.rfftn
    calls = []

    def count_fft(data, *args, **kwargs):
        calls.append(data.shape)
        return fft(data, *args, **kwargs)

    monkeypatch.setattr(np.fft, "rfftn", count_fft)
    plan = Pipeline({"t": t, "alpha": TidalAnisotropy(source=t)})
    saved = CalculatorBase.from_key(plan.signature_key)(sim)
    assert calls == [(6, 6, 6)]
    np.testing.assert_allclose(saved["alpha"]["smoothing"].in_units("pc"), 500)
    assert saved["alpha"]["threshold"] == 0.2
    with pytest.raises(ValueError, match="periodic"):
        t.process(ParticleDeposit(bins)(sim))
    with pytest.raises(ValueError, match="weighted"):
        v_web(ParticleDeposit(bins, "vel", periodic=True)(sim), full_box_size=6, smoothing=0, threshold=0, hubble=70)


@pytest.mark.parametrize("entry", [t_web, v_web, tidal_anisotropy, TWeb, VWeb, TidalAnisotropy])
def test_worked_examples(entry):
    sim, bins = _uniform_box()
    test = doctest.DocTestParser().get_doctest(inspect.getdoc(entry), {"sim": sim, "bins": bins}, entry.__name__, "", 0)
    assert test.examples
    assert doctest.DocTestRunner().run(test).failed == 0


def test_compact_linear_bins_in_replayable_example(capsys):
    from examples.cosmic_web import main

    main()
    assert "|cos(theta)| = 1.00000" in capsys.readouterr().out


def test_unit_conversion_preserves_regular_spacing_of_float32_edges(tmp_path):
    n = 16
    edges = SimArray(np.arange(n + 1, dtype=np.float32) * 100, "pc")
    rho = np.broadcast_to(2 + np.cos(2 * np.pi * np.arange(n) / n), (n, n, n))
    grid = {"axes": tuple("xyz"), "edges": (edges,) * 3, "periodic": True, "density": rho}
    t = t_web(grid, full_box_size=1.6, smoothing=0, threshold=0.1)
    np.testing.assert_allclose(t["eigenvalues"].sum(-1), rho / 2 - 1, atol=1e-14)
    np.testing.assert_allclose(t["edges"][0], np.arange(n + 1) / 10, rtol=1e-14)
    spec = power_spectrum(grid, field="density")
    np.testing.assert_allclose(spec["variance"].sum(), 0.5)
    path = tmp_path / "density.h5"
    write_product(grid, path, field="density")
    restored = t_web(read_product(path), full_box_size=1.6, smoothing=0, threshold=0.1)
    np.testing.assert_array_equal(restored["web_type"], t["web_type"])
    assert edges.dtype == np.float32


def test_tidal_ratios_do_not_overflow_or_underflow_at_intermediate_steps():
    eig = np.array([[1e154, 0, 0], [1e-180, 0, 0]])
    a = tidal_anisotropy(eig)
    np.testing.assert_allclose(a["alpha"], [1, 1e-180], atol=0)
    np.testing.assert_allclose(a["q2"][0], 1e308)
    with pytest.raises(ValueError, match="range"):
        tidal_anisotropy([1e200, 0, 0])
