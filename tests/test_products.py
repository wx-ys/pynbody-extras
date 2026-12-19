"""Physical cutouts, tiled processing, linear WCS and spectral normalization."""

import h5py
import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.columns import ColumnDensity
from pynbodyext.properties.ppv import PPVCube, position_velocity, ppv_spectrum, write_ppv
from pynbodyext.properties.products import (
    PowerSpectrum,
    iter_product_chunks,
    power_spectrum,
    read_product,
    reduce_product,
    write_fits,
    write_product,
)


def test_scalar_velocity_components_recover_kinetic_shell_energy():
    from pynbodyext.properties import velocity_spectrum

    dims = (6, 5, 4)
    box = np.asarray([10.0, 8.0, 5.0])
    edges = tuple(SimArray(np.linspace(0, length, n + 1), "kpc") for n, length in zip(dims, box, strict=True))
    v = SimArray(np.random.default_rng(45).normal(size=(*dims, 3)) * 1e3, "m s^-1")
    wave = SimArray([0.1, 0.9, 1.3, 1.7, 2.5, 3.7, 6.0], "kpc^-1")
    kinetic = velocity_spectrum(v, box, wave)
    variance = np.zeros(len(wave) - 1)
    for component in range(3):
        grid = {"axes": ("x", "y", "z"), "edges": edges, "values": v[..., component]}
        spectrum = power_spectrum(grid, wave)
        np.testing.assert_array_equal(spectrum["count"], kinetic["mode_count"])
        variance += np.asarray(spectrum["variance"].in_units("km^2 s^-2"))
    np.testing.assert_allclose(variance / 2, kinetic["energy"], atol=1e-14)


@pytest.fixture
def field():
    return {
        "axes": ("z", "x", "y"),
        "edges": (SimArray(np.arange(6) * 2000.0, "pc"), SimArray(np.arange(5), "kpc"), SimArray([-1, 0, 1, 3], "kpc")),
        "density": SimArray(np.arange(60, dtype=float).reshape(5, 4, 3), "Msol kpc^-3"),
        "periodic": True,
    }


@pytest.fixture
def ppv():
    sim = pynbody.new(gas=3)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["pos"][:] = [[1, 1, 0], [0, 2.5, 1], [2, 3, 1.5]]
    sim["mass"][:] = [1, 2, 3]
    sim["vx"][:] = [-15, 0, 15]
    grid = Bin1D("z", edges=[-1, 1, 3]) @ Bin1D("y", edges=[0, 1, 2, 3])
    return PPVCube(grid, [-20, -10, 0, 10, 20], systemic_velocity=1)(sim)


def test_streaming_physical_grid_roundtrip_and_region_bounds(field, tmp_path):
    path = tmp_path / "grid.h5"
    calls = []

    def tile(slices):
        calls.append(slices)
        assert all(s.stop - s.start <= 2 for s in slices)
        return field["density"][slices]

    write_product(dict(field, density=tile), path, field="density", chunks=(2, 2, 2))
    assert len(calls) == 3 * 2 * 2
    with h5py.File(path) as f:
        assert f["density"].chunks == (2, 2, 2)
    loaded = read_product(path)
    assert loaded["periodic"] and loaded["axes"] == field["axes"]
    np.testing.assert_allclose(loaded["values"].in_units("Msol kpc^-3"), field["density"])
    region = (slice(1, 4), slice(-2, None), slice(1, 3))
    out = read_product(path, region)
    assert out["periodic"] is False
    np.testing.assert_array_equal(out["density"], field["density"][region])
    np.testing.assert_allclose(out["edges"][0].in_units("kpc"), [2, 4, 6, 8])
    np.testing.assert_allclose(out["edges"][1].in_units("kpc"), [2, 3, 4])
    np.testing.assert_allclose(out["edges"][2].in_units("kpc"), [0, 1, 3])
    with pytest.raises(FileExistsError):
        write_product(field, path, field="density")
    # A partial read should never materialize an unrequested volume.
    seen = np.zeros_like(np.asarray(field["density"]))
    for block, product in iter_product_chunks(path, (2, 1, 2), region=region):
        np.testing.assert_array_equal(product["values"], field["density"][block])
        seen[block] += 1
    expected = np.zeros_like(seen)
    expected[region] = 1
    np.testing.assert_array_equal(seen, expected)


def test_reductions_preserve_units_unequal_widths_and_partial_tiles(field, tmp_path):
    path = tmp_path / "grid.h5"
    write_product(field, path, field="density")
    region = (slice(1, None), slice(1, 4), slice(1, 3))
    data = np.asarray(field["density"])[region]
    opts = {"region": region, "chunks": (3, 2, 1)}
    integral = reduce_product(path, "y", reduction="integral", **opts)
    np.testing.assert_allclose(integral.in_units("Msol kpc^-2"), data[..., 0] + 2 * data[..., 1])
    np.testing.assert_allclose(reduce_product(path, 0, reduction="mean", **opts), data.mean(axis=0))
    np.testing.assert_allclose(reduce_product(path, 1, **opts), data.sum(axis=1))


@pytest.mark.parametrize("legacy", [True, False])
def test_cropped_ppv_keeps_axis_order_and_collapses_in_blocks(ppv, tmp_path, legacy):
    path = tmp_path / "line.h5"
    if legacy:
        write_ppv(ppv, path)
    else:
        write_product(ppv, path, chunks=(1, 2, 3))
    region = (slice(0, 2), slice(1, 3), slice(1, 4))
    cut = read_product(path, region)
    assert cut["axes"] == ("z", "y", "velocity")
    assert cut["x_axis"] == "z" and cut["los_axis"] == "x"
    assert cut["weight_field"] == "mass"
    assert float(cut["systemic_velocity"].in_units("km s^-1")) == 1
    np.testing.assert_allclose(cut["pixel_area"], ppv["pixel_area"][:, 1:])
    np.testing.assert_allclose(cut["velocity_edges"], [-10, 0, 10, 20])
    np.testing.assert_allclose(ppv_spectrum(cut), ppv["cube"][region].sum(axis=(0, 1)))
    np.testing.assert_allclose(reduce_product(path, "y", region=region, chunks=(1, 1, 1)), position_velocity(cut, "z"))
    np.testing.assert_allclose(reduce_product(path, "velocity"), ppv["cube"].sum(axis=2))


def test_block_read_slices_original_dataset(ppv, tmp_path, monkeypatch):
    path = tmp_path / "ppv.h5"
    write_ppv(ppv, path)
    calls = []
    get = h5py.Dataset.__getitem__

    def observed(dataset, key, *args, **kwargs):
        if dataset.name == "/cube":
            calls.append(key)
        return get(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", observed)
    region = (slice(0, 1), slice(1, 2), slice(2, 3))
    assert read_product(path, region)["cube"].shape == (1, 1, 1)
    assert calls == [region]


def test_linear_fits_wcs_first_pixel_and_axis_order(ppv, tmp_path):
    path = tmp_path / "v.fits"
    write_fits(ppv, path)
    content = path.read_bytes()
    assert len(content) % 2880 == 0
    cards = {}
    for i in range(0, len(content), 80):
        card = content[i : i + 80].decode("ascii")
        if card.startswith("END "):
            offset = ((i + 80 + 2879) // 2880) * 2880
            break
        cards[card[:8].strip()] = card[10:].strip().strip("'").strip()
    assert cards["SIMPLE"] == "T" and cards["BITPIX"] == "-64"
    assert cards["BUNIT"] == "solMass"
    assert [cards[f"CNAME{i}"] for i in (1, 2, 3)] == ["z", "y", "velocity"]
    assert [int(cards[f"NAXIS{i}"]) for i in (1, 2, 3)] == [2, 3, 4]
    for i, edges in enumerate((ppv["x_edges"], ppv["y_edges"], ppv["velocity_edges"]), 1):
        centers = 0.5 * (edges[1:] + edges[:-1])
        world = float(cards[f"CRVAL{i}"]) + (np.arange(len(centers)) + 1 - float(cards[f"CRPIX{i}"])) * float(
            cards[f"CDELT{i}"]
        )
        np.testing.assert_allclose(world, centers)
    raw = np.frombuffer(content, dtype=">f8", offset=offset, count=24).reshape(4, 3, 2)
    np.testing.assert_array_equal(raw, ppv["cube"].T)
    with pytest.raises(FileExistsError):
        write_fits(ppv, path)


@pytest.mark.parametrize("shape", [(11,), (8, 7), (5, 6, 8)])
def test_spectrum_parseval_anisotropic_sampling_and_dc(shape):
    rng = np.random.default_rng(5749)
    data = SimArray(4.0 + rng.normal(size=shape), "km s^-1")
    edges = tuple(SimArray(np.arange(n + 1) * (axis + 1) * 1000.0, "pc") for axis, n in enumerate(shape))
    product = {"axes": tuple("xyz"[: len(shape)]), "edges": edges, "values": data}
    result = power_spectrum(product)
    assert result["count"].sum() == data.size
    assert result["power"].units == units.Unit(f"km^2 s^-2 kpc^{len(shape)}")
    np.testing.assert_allclose(result["variance"].sum(), np.asarray(data).var(), rtol=1e-12)
    raw = power_spectrum(product, subtract_mean=False)
    np.testing.assert_allclose(raw["variance"].sum(), np.mean(np.asarray(data) ** 2), rtol=1e-12)


def test_spectrum_known_mode_nonuniform_k_edges_and_conversion():
    n = 24
    signal = np.cos(2 * np.pi * 3 * np.arange(n) / n)
    spatial = {
        "axes": ("x", "y"),
        "edges": (SimArray(np.arange(n + 1), "kpc"), SimArray(np.arange(6), "kpc")),
        "values": SimArray(np.tile(signal[:, None], (1, 5)), "K"),
    }
    result = power_spectrum(spatial, SimArray([0, 700, 820, 830, 900, 5000], "Mpc^-1"))
    np.testing.assert_allclose(result["variance"], [0, 0.5, 0, 0, 0], atol=1e-12)
    assert np.isnan(result["power"][2]) and result["count"][2] == 0
    np.testing.assert_allclose(result["power"].in_units("K^2 kpc^2")[1] * result["count"][1], 60)


def test_power_spectrum_processor_replays_and_serializes():
    sim = pynbody.new(gas=3)
    sim["pos"].units = "kpc"
    sim["mass"] = SimArray([1, 2, 3], "Msol")
    sim["x"][:] = [0.0, 1.0, 2.0]
    sim["O"] = np.full(3, 0.05)
    bins = Bin1D("x", edges=[0, 1, 2, 3]) @ Bin1D("y", edges=[0, 1, 2])
    source = ColumnDensity(bins, element_field="O", atomic_mass="16 m_p")
    proc = PowerSpectrum(k_edges=SimArray(np.linspace(0, 6, 257), "kpc^-1"), field="column_density", source=source)
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(CalculatorBase.from_key(proc.signature_key)(sim)))
    expected = np.var(np.asarray(source(sim)["column_density"]))
    np.testing.assert_allclose(result["variance"].sum(), expected)


def test_invalid_field_shapes_and_units(field, ppv, tmp_path):
    with pytest.raises(ValueError, match="uniform"):
        write_fits(field, tmp_path / "unequal.fits", field="density")
    with pytest.raises(ValueError, match="uniform"):
        power_spectrum(field, field="density")
    with pytest.raises(ValueError, match="spatial"):
        power_spectrum(ppv)
    with pytest.raises(ValueError, match="shape"):
        write_product(dict(field, values=np.zeros(5)), tmp_path / "short.h5")
    with pytest.raises(ValueError, match="finite"):
        power_spectrum({"axes": ("x",), "edges": (SimArray([1, 2], "kpc"),), "values": [np.nan]})


@pytest.mark.parametrize("bad", [(slice(None),), (slice(None, None, -1),) * 3, (slice(1, 1),) * 3, (1, 2, 3)])
def test_invalid_regions(ppv, tmp_path, bad):
    path = tmp_path / "line.h5"
    write_ppv(ppv, path)
    with pytest.raises(ValueError):
        read_product(path, bad)


@pytest.mark.parametrize("bad", [(2, 3), (0, 2, 2), (1.0, 2, 2), (1, 1, False)])
def test_invalid_chunks(field, tmp_path, bad):
    with pytest.raises(ValueError):
        write_product(field, tmp_path / "grid.h5", field="density", chunks=bad)


def test_deposit_metadata_and_cutout_ownership(tmp_path):
    from pynbodyext.properties.fields import ParticleDeposit, sample_grid

    sim = pynbody.new(dm=3)
    sim["pos"].units = "kpc"
    sim["mass"] = SimArray([1.0, 2.0, 3.0], "Msol")
    sim["x"][:] = [0.25, 1.5, 2.3]
    bins = Bin1D("x", edges=[0, 1, 2, 3], include_rightmost=False) @ Bin1D("z", edges=[-1, 1])
    deposited = ParticleDeposit(bins, method="ngp")(sim)
    path = tmp_path / "deposited.h5"
    write_product(deposited, path, field="density", chunks=(2, 1))
    loaded = read_product(path)
    assert loaded["method"] == "ngp" and loaded["include_rightmost"] == (False, True)
    assert np.isnan(sample_grid(loaded, [3, 0], method="ngp"))
    cut = read_product(path, (slice(None, 2), slice(None)))
    np.testing.assert_allclose(sample_grid(cut, [1.5, 0]).in_units("Msol kpc^-2"), 1.0)
    assert np.isnan(sample_grid(cut, [2, 0], method="ngp"))
    np.testing.assert_allclose(
        power_spectrum(deposited, field="density")["variance"], power_spectrum(loaded)["variance"]
    )


def test_partial_product_rejects_interrupted_or_inconsistent_stream(tmp_path, field):
    def inconsistent(slices):
        unit = "K" if slices[0].start == 0 else "cm"
        return SimArray(np.asarray(field["density"][slices]), unit)

    path = tmp_path / "partial.h5"
    with pytest.raises(ValueError, match="units"):
        write_product(dict(field, values=inconsistent), path, chunks=(1, 3, 3))
    with pytest.raises(ValueError, match="Incomplete"):
        read_product(path)


@pytest.mark.parametrize("unit", ["12345.67 Msol kpc^-3", "kpc pc^-1", "1.23456789 kpc"])
def test_preserve_unrounded_unit_scale(field, tmp_path, unit):
    path = tmp_path / "density.h5"
    data = field["density"]
    data.units = unit
    write_product(field, path, field="density")
    np.testing.assert_allclose(read_product(path)["density"].in_units(unit), data, rtol=1.0e-14)


def test_fits_applies_scaled_coordinate_and_value_units_once(tmp_path):
    path = tmp_path / "scale.fits"
    scale = 1.23456789
    edges = SimArray([0.0, 2.0, 4.0], "1.23456789 kpc")
    write_fits({"axes": ("radius",), "edges": (edges,), "values": edges[1:]}, path)
    content = path.read_bytes()
    assert b"BUNIT   = 'kpc" in content and b"CUNIT1  = 'kpc" in content
    cards = {content[i : i + 8].strip(): content[i + 10 : i + 80] for i in range(0, 2880, 80)}
    assert float(cards[b"CRVAL1"]) == pytest.approx(scale, rel=1e-14)
    assert float(cards[b"CDELT1"]) == pytest.approx(2 * scale, rel=1e-14)
    np.testing.assert_allclose(np.frombuffer(content, dtype=">f8", offset=2880, count=2), [2 * scale, 4 * scale])


@pytest.mark.parametrize("mask_edges", [False, True])
def test_masked_data_or_edges_cannot_expose_hidden_values(tmp_path, mask_edges):
    values = np.ma.array([1, 99], mask=[False, True])
    edges = np.ma.array([0, 1, 2], mask=[False, True, False])
    grid = {
        "axes": ("x",),
        "edges": (edges if mask_edges else edges.data,),
        "values": values.data if mask_edges else values,
    }
    with pytest.raises(ValueError, match="masked"):
        write_product(grid, tmp_path / "masked.h5")
    with pytest.raises(ValueError, match="masked"):
        write_fits(grid, tmp_path / "masked.fits")
    with pytest.raises(ValueError, match="masked"):
        power_spectrum(grid)


def test_masked_stream_and_wavenumber_edges_are_rejected(tmp_path):
    values = np.ma.array([1, 99], mask=[False, True])
    grid = {"axes": ("x",), "edges": ([0, 1, 2],), "values": lambda s: values[s]}
    with pytest.raises(ValueError, match="masked"):
        write_product(grid, tmp_path / "masked.h5", chunks=(1,))
    with pytest.raises(ValueError, match="masked"):
        power_spectrum(dict(grid, values=values.data), k_edges=values)


def test_defaults_bound_spectral_bins_on_very_thin_slices():
    wave = {"axes": ("x", "y"), "edges": ([0, 1, 2], [0, 1.0e-5, 2.0e-5]), "values": np.eye(2)}
    out = power_spectrum(wave)
    assert len(out["k"]) <= 4
    np.testing.assert_allclose(out["variance"].sum(), 0.25)


def test_fft_matches_independent_full_complex_sum_across_many_blocks():
    # Odd and even lengths with non-cubic geometry and partial final tiles.
    rng = np.random.default_rng(47)
    signal = rng.normal(size=(67, 74, 21))
    edges = tuple(np.arange(n + 1) * d for n, d in zip(signal.shape, [1.0, 2.0, 3.0], strict=True))
    grid = {"axes": ("x", "y", "z"), "edges": edges, "values": signal}
    wave = np.linspace(0.0, 4.0, 31)
    calc = power_spectrum(grid, wave, subtract_mean=False)
    axes = [np.fft.fftfreq(n, d=d) * 2 * np.pi for n, d in zip(signal.shape, [1.0, 2.0, 3.0], strict=True)]
    k = np.sqrt(sum(q**2 for q in np.meshgrid(*axes, indexing="ij")))
    variance = np.abs(np.fft.fftn(signal) / signal.size) ** 2
    expected = np.histogram(k, bins=wave, weights=variance)[0]
    np.testing.assert_allclose(calc["variance"], expected, atol=1.0e-13)
    np.testing.assert_array_equal(calc["count"], np.histogram(k, bins=wave)[0])


def test_local_ppv_spectra_are_sampled_on_spatial_axes_only(ppv, tmp_path):
    from pynbodyext.properties.fields import sample_grid

    path = tmp_path / "cube.h5"
    write_ppv(ppv, path)
    cut = read_product(path, (slice(None), slice(1, 3), slice(0, 3)))
    samples = sample_grid(cut, [[0.0, 1.5], [2.0, 2.5]], field="cube")
    np.testing.assert_allclose(samples.in_units("Msol"), ppv["cube"][[0, 1], [1, 2], :3])
    assert samples.shape == (2, 3)


def test_fits_rejects_unresolved_cosmological_scale_and_formats_fractional_powers(tmp_path):
    result = {"axes": ("x",), "edges": ([0, 1, 2],), "values": SimArray([1.0, 2.0], "Msol h^-1")}
    with pytest.raises(ValueError, match="physical"):
        write_fits(result, tmp_path / "cosmological.fits")
    result["values"].units = "g^1/2 cm^-1/2 s^-1"
    path = tmp_path / "magnetic.fits"
    write_fits(result, path)
    assert b"g(1/2) cm(-1/2) s-1" in path.read_bytes()[:2880]
