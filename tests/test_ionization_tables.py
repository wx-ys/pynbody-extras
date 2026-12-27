"""Synthetic equilibrium grids and local-file replay without network access."""

from itertools import product

import h5py
import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext import Database
from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import IonizationEquilibrium, interpolate_ionization, ionization_table, load_ionization_table


def grid():
    axes = {"z": [0, 2], "log_T": [2, 4, 7], "log_Z": [-3, 0], "log_nH": [-6, 2], "flux": [1, 2]}
    z, t, metal, n, flux = np.meshgrid(*axes.values(), indexing="ij")
    value = (z * t + metal * n / 10 + flux) / 100 + 0.2
    return ionization_table(
        axes,
        {"CIV": value, "OVI": -10 * value},
        log_fields=("OVI",),
        extra_units={"flux": "erg cm^-2 s^-1"},
        source="analytic fixture",
        equilibrium="PIE",
        background="variable local flux",
    )


def test_all_grid_nodes_and_multilinear_interior():
    table = grid()
    for z, t, metal, n, flux in product([0, 1.1, 2], [2, 4, 5.125, 7], [-3, -0.5, 0], [-6, -1, 2], [1, 1.1, 2]):
        v = interpolate_ionization(table, T=10**t, nH=10**n, Z=10**metal, z=z, flux=flux)
        expected = (z * t + metal * n / 10 + flux) / 100 + 0.2
        assert v["valid"]
        assert float(v["CIV"]) == pytest.approx(expected, rel=2e-14)
        assert float(v["OVI"]) == pytest.approx(10 ** (-10 * expected), rel=2e-14)


def test_direct_grid_coordinates_resolve_their_cosmological_units():
    gas = pynbody.new(gas=2)
    gas.properties.update(a=0.5, h=0.7)
    gas["density"] = SimArray([1.0, 2.0], "cm^-3 a^-3 h^2")
    table = ionization_table({"nH": [1, 10], "T": [1e4]}, {"HI": [[0], [1]]}, source="fixture", equilibrium="CIE")
    out = interpolate_ionization(table, T=1e4, nH=gas["density"])
    np.testing.assert_allclose(out["HI"], (np.array([3.92, 7.84]) - 1) / 9)


def test_unit_fraction_plateau_survives_multilinear_weight_roundoff():
    table = ionization_table(
        {"z": [0, 1], "T": [1, 2], "nH": [1, 2], "Z": [0, 1]},
        {"OVI": np.ones((2, 2, 2, 2))},
        source="fixture",
        equilibrium="PIE",
        background="uniform",
    )
    z, t, n, metal = np.random.default_rng(0).random((4, 1000))
    f = interpolate_ionization(table, z=z, T=1 + t, nH=1 + n, Z=metal)["OVI"]
    np.testing.assert_allclose(f, 1, rtol=1e-15)
    assert (f <= 1).all()


@pytest.mark.parametrize("extra", [{}, {"H2": [0.0, 0.0]}])
def test_log_hydrogen_closure_preserves_ratios_below_machine_range(extra):
    table = ionization_table(
        {"log_T": [4, 5]},
        {"HI": [0, -700], "HII": [-702, 0], **extra},
        source="trace",
        equilibrium="CIE",
        log_fields=("HI", "HII"),
    )
    sampled = interpolate_ionization(table, T=10**4.5)
    # Geometric means of 10^-350 and 10^-351 have the representable ratio 10:1.
    np.testing.assert_allclose([sampled["HI"], sampled["HII"]], [10 / 11, 1 / 11], rtol=1e-12)


def test_closed_log_group_keeps_a_representable_trace_even_with_a_normal_dominant_term():
    table = ionization_table(
        {"log_T": [4, 5]},
        {"HI": [0, -600], "HII": [-700, 0], "OVI": [-9, -7]},
        source="trace",
        equilibrium="CIE",
        log_fields=("HI", "HII", "OVI"),
    )
    out = interpolate_ionization(table, T=[1e4, 10**4.5, 1e5])
    # The unnormalized terms at the midpoint are 10^-300 and 10^-350.
    np.testing.assert_allclose(out["HII"], [0, 1e-50, 1], atol=0, rtol=1e-12)
    np.testing.assert_allclose(out["OVI"], [1e-9, 1e-8, 1e-7], atol=0, rtol=1e-12)


def test_bounds_batching_and_missing_coordinates():
    q = {"T": np.array([1, 100, 1e4, 1e7, 1e10]), "nH": 1, "Z": 1, "z": 0, "flux": 1}
    table = grid()
    with pytest.raises(ValueError, match="outside"):
        interpolate_ionization(table, **q)
    clipped = interpolate_ionization(table, bounds="clip", batch_size=2, **q)
    np.testing.assert_array_equal(clipped["valid"], [False, True, True, True, False])
    np.testing.assert_allclose(clipped["CIV"], 0.21)
    masked = interpolate_ionization(table, bounds="nan", **q)
    np.testing.assert_array_equal(np.isfinite(masked["OVI"]), clipped["valid"])
    for name, value in [("T", 0), ("nH", -1), ("Z", -1), ("flux", np.nan), ("z", -1)]:
        with pytest.raises(ValueError):
            interpolate_ionization(table, bounds="clip", **{**q, name: value})
    with pytest.raises(ValueError, match="flux"):
        interpolate_ionization(table, T=1e4, nH=1, Z=1, z=1)
    with pytest.raises(ValueError):
        interpolate_ionization(table, batch_size=0, **q)
    out = interpolate_ionization(table, bounds="clip", T=1e4, nH=1, Z=0.0, z=1, flux=1)
    assert not out["valid"]


def test_particle_extra_coordinate_scaling_and_identity():
    g = pynbody.new(gas=2)
    g["mass"].units = "Msol"
    g["rho"] = SimArray([units.m_p.in_units("g") / 0.7] * 2, "g cm^-3")
    g["temp"] = SimArray([1e4, 1e5], "K")
    g["Z"] = np.array([0.00134, 0.0134])
    g["F"] = SimArray([1.5e-3, 1e-3], "W m^-2")
    g.properties["a"] = 0.5
    opts = {"table": grid(), "metallicity": "Z", "coordinates": {"flux": "F"}}
    model = IonizationEquilibrium(0.7, **opts)
    original = model.signature_key
    opts["coordinates"]["flux"] = "missing"
    assert model.signature_key == original
    expected = interpolate_ionization(grid(), T=[1e4, 1e5], nH=1, Z=[0.1, 1], z=1, flux=[1.5, 1])
    np.testing.assert_allclose(model(g)["fCIV"], expected["CIV"])
    np.testing.assert_allclose(CalculatorBase.from_key(original)(g)["fOVI"], expected["OVI"])
    with pytest.raises(ValueError):
        model.field("nOVI")
    with pytest.raises(ValueError):
        IonizationEquilibrium(0.7, table=grid(), metallicity="Z")


@pytest.mark.parametrize(
    ("axes", "values"),
    [
        ({"T": [1, 1]}, {"CIV": [0.1, 0.2]}),
        ({"T": [3, 2]}, {"CIV": [0.1, 0.2]}),
        ({"T": [0, 1]}, {"CIV": [0.1, 0.2]}),
        ({"T": [1, np.inf]}, {"CIV": [0.1, 0.2]}),
        ({"T": [1, 2]}, {"CIV": [0, 2]}),
        ({"T": [1, 2]}, {"CIV": [0.1, np.nan]}),
        ({"T": [1, 2]}, {"CIV": [0.1]}),
        ({"T": [1, 2]}, {"OXX": [0.1, 0.2]}),
        ({"T": [1, 2]}, {"HI": [0.6, 0.2], "HII": [0.7, 0.8]}),
        ({"T": [1, 2]}, {"cooling": [1, 2], "heating": [0, -1]}),
        ({"T": [1, 2], "log_T": [0, 1]}, {"HI": np.ones((2, 2))}),
    ],
)
def test_invalid_grids(axes, values):
    with pytest.raises(ValueError):
        ionization_table(axes, values, source="fixture", equilibrium="CIE")


def write_element_file(path, offset):
    with h5py.File(path, "w") as handle:
        values = np.full((9, 2, 2, 2), -15.0)
        values[5] = np.arange(8).reshape(2, 2, 2) - 9.0 - offset
        ds = handle.create_dataset("O", data=values)
        ds.attrs["Parameter1"] = [-2.0, 0.0]
        ds.attrs["Parameter2"] = [0.0, 2.0]
        ds.attrs["Temperature"] = [4.0, 6.0]


def test_selected_file_channels_compact_replay_and_invalidation(tmp_path):
    path = tmp_path / "local.h5"
    write_element_file(path, 0)
    settings = {"format": "hummels17", "fields": ["OVI"], "background": "HM12", "shielded": False}
    table = load_ionization_table(path, **settings)
    assert len(table["sha256"]) == 64
    q = {"nH": 0.1, "z": 1, "T": 1e5}
    assert float(interpolate_ionization(table, **q)["OVI"]) == pytest.approx(10**-5.5)
    model = IonizationEquilibrium(0.7, table=table)
    key = model.signature_key
    assert len(key) < 5000
    write_element_file(path, 1)
    with pytest.raises(ValueError, match="digest|changed|checksum"):
        interpolate_ionization(table, **q)
    other = load_ionization_table(path, **settings)
    assert float(interpolate_ionization(other, **q)["OVI"]) == pytest.approx(10**-6.5)
    assert key != IonizationEquilibrium(0.7, table=other).signature_key
    path.unlink()
    assert CalculatorBase.from_key(key).signature_key == key
    with pytest.raises(FileNotFoundError):
        interpolate_ionization(other, **q)


def test_published_volume_channels_primordial_bin_and_separate_rates(tmp_path):
    path = tmp_path / "joint.hdf5"
    shape = (2, 2, 3, 2)
    with h5py.File(path, "w") as handle:
        for key, knots in {
            "RedshiftBins": [0, 1],
            "TemperatureBins": [3, 5],
            "MetallicityBins": [-50, -4, 0],
            "DensityBins": [-4, 2],
        }.items():
            handle["TableBins/" + key] = knots
        handle["Tdep/HydrogenFractionsVol"] = np.broadcast_to(np.log10([0.2, 0.5, 0.3]), (*shape, 3))
        o = np.full((*shape, 9), -9.0)
        o[..., 5] = -1.0
        o[:, :, 0, :, 5] = -8.0
        handle["Tdep/IonFractions/04oxygen"] = o
        handle["Tdep/ElectronFractions"] = np.full((*shape, 14), np.log10(0.51))
        handle["Tdep/GridFails"] = np.zeros(shape, dtype="i")
        for key in ("Cooling", "Heating"):
            handle["Identifier" + key] = np.array([b"Other", b"TotalPrim", b"TotalMetal"])
            handle["Tdep/" + key] = np.broadcast_to([-20, -23, -24], (*shape, 3))
    table = load_ionization_table(
        path,
        format="ps20",
        fields=("HI", "HII", "H2", "OVI", "electron_abundance", "cooling", "heating"),
        background="fiducial",
        shielded=True,
    )
    q = {"T": 1e4, "z": 0, "nH": 1}
    data = interpolate_ionization(table, Z=[0, 0.1], **q)
    np.testing.assert_allclose(data["OVI"], [1e-8, 0.1], atol=0)
    np.testing.assert_allclose(data["H2"], 0.3)
    np.testing.assert_allclose(data["electron_abundance"], 0.51)
    np.testing.assert_allclose(data["cooling"], 1.1e-23, atol=0)
    np.testing.assert_allclose(data["heating"], 1.1e-23, atol=0)
    with pytest.raises(ValueError, match="outside"):
        interpolate_ionization(table, Z=1e-6, **q)
    with h5py.File(path, "r+") as handle:
        handle["Tdep/GridFails"][1, 1, 2, 1] = 1
        handle["Tdep/HydrogenFractionsVol"][1, 1, 2, 1] = np.nan
    table = load_ionization_table(path, format="ps20", fields=table["fields"], background="fiducial", shielded=True)
    assert interpolate_ionization(table, Z=1, **q)["valid"]
    bad = dict(q, z=0.5, Z=1)
    for bounds in ("raise", "clip"):
        with pytest.raises(ValueError, match="failed"):
            interpolate_ionization(table, bounds=bounds, **bad)
    masked = interpolate_ionization(table, bounds="nan", **bad)
    assert not masked.pop("valid") and all(np.isnan(v) for v in masked.values())


def test_single_plane_and_machine_roundoff(tmp_path):
    path = tmp_path / "selection.h5"
    write_element_file(path, 0)
    table = load_ionization_table(
        path, format="hummels17", fields=["OVI"], background="HM12", shielded=False, redshift=0
    )
    assert len(dict(table["axes"])["z"]) == 1
    # A redshift-zero snapshot can retain a one-ulp scale-factor error.
    q = {"nH": 1.0, "T": 1e4}
    got = interpolate_ionization(table, z=np.finfo(float).eps, **q)
    assert got["valid"] and got["OVI"] == pytest.approx(1e-5)
    with pytest.raises(ValueError, match="outside"):
        interpolate_ionization(table, z=1e-8, **q)


def test_plane_selection_rejects_malformed_parent_grid_and_external_channels(tmp_path):
    p = tmp_path / "parent.h5"
    other = tmp_path / "other.h5"
    write_element_file(p, 0)
    opts = {"format": "hummels17", "fields": ["OVI"], "background": "HM12", "shielded": False, "redshift": 0}
    with h5py.File(p, "r+") as f:
        f["O"].attrs["Parameter2"] = [0, 0]
    with pytest.raises(ValueError, match="increas"):
        load_ionization_table(p, **opts)
    write_element_file(other, 1)
    with h5py.File(p, "w") as f:
        f["O"] = h5py.ExternalLink(str(other), "/O")
    with pytest.raises(ValueError, match="pinned file"):
        load_ionization_table(p, **opts)


def test_published_repeated_selection_reuses_the_grid(tmp_path, monkeypatch):
    p = tmp_path / "cached.h5"
    write_element_file(p, 0)
    opts = {"format": "hummels17", "fields": ["OVI"], "background": "HM12", "shielded": False, "redshift": 0}
    cold = load_ionization_table(p, **opts)

    def no_read(*args, **kwargs):
        pytest.fail("A warm grid should not reopen a file.")

    monkeypatch.setattr(h5py, "File", no_read)
    warm = load_ionization_table(p, **opts)
    for table in (cold, warm):
        value = interpolate_ionization(table, T=1e4, nH=1, z=0)
        assert value["OVI"] == pytest.approx(1e-5)


def test_reject_inconsistent_grid_metadata_and_impossible_ionic_budgets():
    for values in ({"OVI": [0.8, 0.8], "OVII": [0.4, 0.2]}, {"HI": [0.5, 0.5], "H2": [0.3, 0.3]}):
        with pytest.raises(ValueError):
            ionization_table({"T": [1, 2]}, values, source="impossible", equilibrium="CIE")
    with pytest.raises(ValueError):
        ionization_table(
            {"T": [1, 2]},
            {"heating": [0, np.log10(np.finfo(float).max)]},
            source="overflow",
            equilibrium="CIE",
            log_fields=("heating",),
        )
    table = grid()
    for patch in (
        {"fields": ("CIV",)},
        {"log_fields": ("HI",)},
        {"axes": table["axes"][:-1]},
        {"data": np.full_like(table["data"], np.nan)},
    ):
        with pytest.raises(ValueError):
            interpolate_ionization({**table, **patch}, T=1e4, z=0, Z=1, nH=1, flux=1)


def test_local_custom_grid_recipe_roundtrips_through_database(tmp_path):
    path = tmp_path / "channels.h5"
    t, n = np.linspace(2, 8, 61), np.linspace(-6, 6, 241)
    with h5py.File(path, "w") as h:
        h["ions/O5"] = -4 + t[:, None] / 3 + n[None, :] / 10
        h["rates/loss"] = np.full((len(t), len(n)), 2e-23)
    axes = {"log_T": t, "log_nH": n}
    fields = {"OVI": "ions/O5", "cooling": "rates/loss"}
    table = ionization_table(axes, fields, path=path, source="local grid", equilibrium="CIE", log_fields=["OVI"])
    assert "data" not in table and table["sha256"]
    model = IonizationEquilibrium(0.7, table=table, elements={"O": 0.02})
    assert len(model.signature_key) < 15000
    fields["OVI"] = "missing"
    # Save a small gas fixture with a real input identity.
    (tmp_path / "units.param").write_text("dKpcUnit = 1\ndMsolUnit = 1\nbComove = 0\n")
    s = pynbody.new(gas=2)
    s["pos"].units, s["mass"].units, s["vel"].units = "kpc", "Msol", "km s^-1"
    s["mass"][:] = [1, 2]
    s["rho"] = SimArray([1e6, 1e8], "Msol kpc^-3")
    s["temp"] = SimArray([1e3, 1e6], "K")
    s["smooth"] = SimArray([0.1, 0.2], "kpc")
    s["metals"] = np.full(2, 0.02)
    s["phi"] = SimArray([0.0, 0.0], "km^2 s^-2")
    s.properties["time"] = 0.0
    s.write(fmt=pynbody.snapshot.tipsy.TipsySnap, filename=str(tmp_path / "cells"))
    gas = pynbody.load(str(tmp_path / "cells"))
    gas.physical_units()
    with Database(tmp_path / "budget.sqlite") as db:
        fresh = model.run(gas)
        ref = fresh.save(db, name="ions")
        expected = 10 ** (-4 + np.log10(np.asarray(gas["temp"])) / 3 + np.log10(np.asarray(fresh.value["nH"])) / 10)
        np.testing.assert_allclose(fresh.value["fOVI"], expected)
        np.testing.assert_allclose(db.fetch(ref).calculator(gas)["mOVI"], fresh.value["mOVI"])
    path.unlink()
    with Database(tmp_path / "budget.sqlite") as db:
        saved = db.snapshots["cells"].results["ions"]
        np.testing.assert_allclose(saved.value["nOVI"].in_units("cm^-3"), fresh.value["nOVI"])
        np.testing.assert_allclose(
            saved.value["radiative_cooling"].in_units("erg g^-1 s^-1"), fresh.value["radiative_cooling"]
        )
        assert saved.calculator.signature_key == model.signature_key
        with pytest.raises(FileNotFoundError):
            saved.calculator(gas)


def test_published_ion_is_independent_of_which_other_fields_are_requested(tmp_path):
    path = tmp_path / "element.h5"
    with h5py.File(path, "w") as f:
        h = f.create_dataset("H", data=np.log10([[[[0.01, 0.49]]], [[[0.99, 0.51]]]]))
        h.attrs["Temperature"] = [4, 6]
        h.attrs["Parameter1"] = [-3]
        h.attrs["Parameter2"] = [0]
    opts = {"format": "hummels17", "background": "test", "shielded": False}
    q = {"T": 1e5, "nH": 1e-3, "z": 0}
    single = interpolate_ionization(load_ionization_table(path, fields=["HI"], **opts), **q)
    both = interpolate_ionization(load_ionization_table(path, fields=["HI", "HII"], **opts), **q)
    assert set(single) == {"HI", "valid"}
    np.testing.assert_allclose(single["HI"], both["HI"])


def test_singleton_axes_still_validate_and_broadcast_without_interpolation(monkeypatch):
    from scipy import interpolate

    grid = ionization_table(
        {"T": [1e4], "z": [0]},
        {"CIV": [[-2.0]]},
        log_fields=["CIV"],
        source="single knot",
        equilibrium="PIE",
        background="test",
    )

    # All dimensions are fixed. Avoid even constructing a high-dimensional stencil.
    def no_stencil(*args, **kwargs):
        pytest.fail("A constant grid needs no interpolation stencil.")

    monkeypatch.setattr(interpolate, "RegularGridInterpolator", no_stencil)
    result = interpolate_ionization(grid, T=np.array([[1e4], [2e4]]), z=[0, 1], bounds="nan", batch_size=1)
    np.testing.assert_allclose(result["CIV"], [[0.01, np.nan], [np.nan, np.nan]])
    np.testing.assert_array_equal(result["valid"], [[True, False], [False, False]])
    clipped = interpolate_ionization(grid, T=[], z=0)
    assert clipped["CIV"].shape == (0,)
    with pytest.raises(ValueError, match="outside"):
        interpolate_ionization(grid, T=1e4, z=0.1)


def test_asinh_preserves_nodes_zero_closure_and_thermal_interpolation():
    scale = 1e-7
    table = ionization_table(
        {"log_T": [4, 6]},
        {
            "HI": [1, 0],
            "HII": [0, 1],
            "OVI": [-30, -4],
            "CIV": [0, 1e-5],
            "electron_abundance": [-4, 0],
            "cooling": [-23, -21],
            "heating": [0, 1e-22],
        },
        log_fields=["OVI", "electron_abundance", "cooling"],
        source="Trace population test",
        equilibrium="CIE",
        asinh_scale=scale,
    )
    expected = scale * np.sinh(np.mean(np.arcsinh(np.array([1e-30, 1e-4]) / scale)))
    for batch in (1, 100):
        out = interpolate_ionization(table, T=[1e4, 1e5, 1e6], batch_size=batch)
        np.testing.assert_allclose(out["OVI"], [1e-30, expected, 1e-4], rtol=1e-12, atol=0)
        np.testing.assert_allclose(out["HI"], [1, 0.5, 0])
        np.testing.assert_allclose(out["HII"], [0, 0.5, 1])
        assert out["CIV"][0] == 0
        np.testing.assert_allclose(out["electron_abundance"], [1e-4, 1e-2, 1])
        np.testing.assert_allclose(out["cooling"], [1e-23, 1e-22, 1e-21], atol=0)
        np.testing.assert_allclose(out["heating"], [0, 5e-23, 1e-22], atol=0)
    cell = ionization_table({"T": [5]}, {"OI": [0.35]}, equilibrium="CIE", source="single", asinh_scale=1e-7)
    assert float(interpolate_ionization(cell, T=5)["OI"]) == pytest.approx(0.35)
    for value in (0, -1, 2, True, np.nan, np.nextafter(0.0, 1.0)):
        with pytest.raises(ValueError):
            ionization_table({"T": [1]}, {"HI": [1]}, source="invalid", equilibrium="CIE", asinh_scale=value)


def test_asinh_external_cache_and_signature_are_separate(tmp_path):
    p = tmp_path / "table.h5"
    write_element_file(p, 0)
    opts = {"format": "hummels17", "fields": ["OVI"], "background": "HM12", "shielded": False}
    raw = load_ionization_table(p, **opts)
    soft = load_ionization_table(p, **opts, asinh_scale=1e-6)
    model = IonizationEquilibrium(0.7, table=soft, redshift=1, mass_field=None)
    assert model.signature_key != IonizationEquilibrium(0.7, table=raw, redshift=1, mass_field=None).signature_key
    q = {"nH": 0.1, "z": 1, "T": 1e5}
    expected = 1e-6 * np.sinh(np.mean(np.arcsinh(10.0 ** (np.arange(8) - 9) / 1e-6)))
    for table in (soft, raw, soft):
        got = float(interpolate_ionization(table, **q)["OVI"])
        assert got == pytest.approx(10**-5.5 if table is raw else expected)
    gas = pynbody.new(gas=1)
    gas["rho"] = SimArray([units.m_p.in_units("g") / 7], "g cm^-3")
    gas["temp"] = SimArray([1e5], "K")
    np.testing.assert_allclose(CalculatorBase.from_key(model.signature_key)(gas)["fOVI"], expected)
