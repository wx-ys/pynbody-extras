"""Gas maps compare independent physical totals, archived fields, and the original graph API."""

import numpy as np
import pynbody
import pytest
from calculate_helpers import portable
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ColumnCoverage
from pynbodyext.calculate.bins._measurements import _gas_maps
from pynbodyext.calculate.interfaces import make_node
from pynbodyext.extensions.bin_derived import gas_maps
from pynbodyext.properties import ColumnDensity, CoveringFraction, GasProjection, covering_fraction


@pytest.fixture
def cloud():
    sim = pynbody.new(gas=4, dm=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "cm", "km s^-1", "g"
    gas = sim.gas
    gas["pos"][:] = [[0.2, 0, 1], [0.5, 0.4, -3], [2, 0.2, -1], [9, 2, 1]]
    gas["mass"][:] = [4, 3, 4, 10]
    gas["vz"][:] = [10, -20, -4, 1]
    gas["rho"] = SimArray([2, 3, 1, 2], "g cm^-3")
    gas["ion"] = SimArray([3, 2, 1, 6], "cm^-3")
    gas["temp"] = SimArray([1, 2, 1, 3], "1e5 K")
    gas["O"] = np.array([0.2, 0.3, 0.1, 0.4])
    gas["frac"] = SimArray([0.5, 0, 1, 1], "1")
    gas["nH"] = SimArray([4, 3, 2, 1], "cm^-3")
    gas["band"] = SimArray([1, 2, 3, 4], "erg cm^3 s^-1")
    return sim


def grid():
    return Bin1D("x", edges=[0, 1, 3]) @ Bin1D("y", edges=[-1, 1, 3, 4])


def test_phase_maps_and_area_are_individually_replayable(cloud):
    xy = grid()
    gas = cloud.gas
    query = xy.queries.column_density("ion", temperature_cuts=["2e5 K"])
    assert query == gas_maps.column_density("ion", temperature_cuts=SimArray([200], "1000 K"))
    plan = xy.with_active([query.column_density, query.phase_columns[1], "pixel_area"])
    live = CalculatorBase.from_key(plan.signature_key)(gas)
    saved = portable(live)
    np.testing.assert_allclose(saved[query.column_density].in_units("cm^-2"), [[4, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(saved[query.phase_columns[1]], [[1, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(saved["pixel_area"].in_units("cm^2"), [[2, 2, 1], [4, 4, 2]])
    with pytest.raises(KeyError):
        _ = saved[query.phase_columns[0]]
    reference = ColumnDensity(xy, "ion", temperature_cuts=["2e5 K"])(gas)
    for index, phase in enumerate(query.phase_columns):
        np.testing.assert_allclose(live[phase], reference["phase_columns"][..., index])
    np.testing.assert_allclose(live[query.column_density].image.data, reference["column_density"].T)


def test_columns_from_element_do_not_require_density_or_temperature(cloud):
    gas = cloud.gas
    del gas["rho"]
    del gas["temp"]
    bins = grid()(gas)
    query = bins.queries.column_density(element_field="O", atomic_mass="16 m_p", ion_fraction_field="frac")
    column = bins[query.column_density]
    np.testing.assert_allclose(np.asarray(column) * units.m_p.in_units("g") * 16, [[0.2, 0, 0], [0.1, 0, 0]])


def test_sz_and_band_maps_match_original_projection(cloud):
    xy = grid()
    gas = cloud.gas
    options = {"electron_field": "ion", "xray_coefficient_field": "band"}
    expected = GasProjection(xy, **options)(gas)
    maps = xy.queries.gas_projection(**options)
    live = xy(gas)
    for key in ("optical_depth", "compton_y", "ksz_delta_t_over_t", "xray_luminosity", "xray_surface_brightness"):
        actual = live[getattr(maps, key)]
        np.testing.assert_allclose(actual.in_units(expected[key].units), expected[key])
    np.testing.assert_array_equal(live[maps.count], expected["count"])
    np.testing.assert_allclose(live[maps.pixel_area], expected["pixel_area"])
    np.testing.assert_allclose(live[maps.xray_luminosity], [[36, 0, 0], [24, 0, 0]])
    gas["ne"] = gas["ion"]
    np.testing.assert_allclose(live["compton_y"], live[maps.compton_y])


def test_only_emissivity_no_implicit_model(cloud):
    gas = cloud.gas
    gas["emission"] = (gas["ion"] * gas["nH"] * gas["band"]).in_units("W m^-3")
    del gas["temp"]
    gas["vel"][:] = np.nan
    xy = grid()
    maps = xy.queries.gas_projection(sz=False, emissivity_field="emission")
    plan = xy[maps.xray_luminosity]
    np.testing.assert_allclose(CalculatorBase.from_key(plan.signature_key)(gas), [[36, 0, 0], [24, 0, 0]])
    with pytest.raises(ValueError, match="SZ"):
        _ = maps.compton_y
    with pytest.raises(ValueError, match="X-ray"):
        _ = xy.queries.gas_projection().xray_luminosity


def test_coverage_live_detached_and_replayed_with_bin_order_mask(cloud):
    xy = grid()
    gas = cloud.gas
    field = xy[xy.queries.column_density("ion").column_density]
    values = field(gas)
    mask = np.array([[True, False, False], [True, False, False]])
    args = ("2 cm^-2", ["0 cm", "4 cm", "5 cm"])
    op = ColumnCoverage(*args, mask=mask)
    dynamic = make_node("column_coverage", *args, mask=mask)
    assert type(dynamic) is ColumnCoverage
    bound = op(field)
    expected = covering_fraction(ColumnDensity(xy, "ion")(gas), *args, mask=mask)
    replay = CalculatorBase.from_key(bound.signature_key)
    assert field.covering_fraction(*args, mask=mask).signature_key == bound.signature_key
    mask[:] = False
    for result in (
        op.apply(values),
        dynamic.apply(values),
        op.apply(portable(values)),
        replay(gas),
        values.covering_fraction(*args, mask=op.mask),
    ):
        for name, value in expected.items():
            np.testing.assert_allclose(result[name].in_units(value.units), value)
    np.testing.assert_allclose(expected["covering_fraction"], [1 / 3, np.nan])
    legacy = CoveringFraction(*args, source=field)(gas)
    np.testing.assert_allclose(legacy["covering_fraction"], [2 / 13, 0])
    with pytest.raises(ValueError, match="grid"):
        op.apply(values.T)


def test_coverage_uses_physical_area_after_archive(cloud):
    cloud.properties.update(a=0.5, h=0.25)
    cloud["pos"].units = "kpc a h^-1"
    xy = grid()
    query = xy.queries.column_density("ion").column_density
    archived = portable(xy.with_active([query])(cloud.gas))
    result = ColumnCoverage(0, [0, 10]).apply(archived[query])
    np.testing.assert_allclose(result["valid_area"].in_units("kpc^2"), [60])


def test_invalid_inputs_never_fall_back_to_defaults(cloud):
    for settings in (
        {},
        {"number_field": "ion", "atomic_mass": 2},
        {"number_field": "ion", "temperature_cuts": [3, 2]},
    ):
        with pytest.raises(ValueError):
            gas_maps.column_density(**settings)
    with pytest.raises(ValueError):
        gas_maps.gas_projection(sz=False)
    query = gas_maps.column_density("ion")
    with pytest.raises(ValueError, match="gas"):
        _ = grid()(cloud)[query.column_density]
    with pytest.raises((ValueError, KeyError)):
        _ = (Bin1D("rxy", nbins=2) @ Bin1D("z", nbins=2))(cloud.gas)[query.column_density]
    with pytest.raises(KeyError):
        _ = grid()(cloud.gas)[gas_maps.column_density("unavailable").column_density]


def test_family_projection_shares_only_identically_configured_fields(cloud, monkeypatch):
    live = grid()(cloud).gas
    first = live.queries.gas_projection(electron_field="ion")
    second = live.queries.gas_projection(electron_field="nH")
    calls = []
    measure = _gas_maps.project_gas

    def track(sim, params, bins):
        calls.append(params.electron_field)
        return measure(sim, params, bins)

    monkeypatch.setattr(_gas_maps, "project_gas", track)
    a = live[first.optical_depth]
    b = live[second.optical_depth]
    assert a[0, 0] != b[0, 0]
    saved = portable(live)
    with pytest.raises(KeyError):
        _ = saved[first.compton_y]
    assert live[first.compton_y][0, 0] > 0
    assert calls == ["ion", "nH"]
    assert live[first.ksz_delta_t_over_t].provenance["los_axis"] == "z"


def test_live_column_coverage_uses_only_measured_data(cloud):
    live = grid()(cloud).gas
    column = live[live.queries.column_density("ion").column_density]
    cloud["pos"][:] = np.nan
    coverage = column.covering_fraction("0.5 cm^-2", ["0 cm", "4 cm"], half_angle_deg=20)
    np.testing.assert_allclose(coverage["covering_fraction"], [1])
    np.testing.assert_allclose(coverage["valid_area"].in_units("cm^2"), [6])
    with pytest.raises(ValueError, match="mask"):
        column.covering_fraction(0, [0, 1], mask=np.ones((3, 2), dtype=bool))


def test_actual_gadget_element_mass_after_field_replay(subfind):
    gas = subfind.gas[np.arange(0, 1024, 2)]
    xy = Bin1D("x", nbins=8) @ Bin1D("y", nbins=7)
    oxygen = xy.queries.column_density(element_field="O", atomic_mass="16 m_p")
    plan = xy.with_active([oxygen.column_density, oxygen.pixel_area])
    saved = portable(CalculatorBase.from_key(plan.signature_key)(gas))
    atoms = np.asarray(saved[oxygen.column_density]) * np.asarray(saved[oxygen.pixel_area].in_units("cm^2"))
    expected = np.asarray(gas["mass"].in_units("g"), dtype=float) @ np.asarray(gas["O"], dtype=float)
    np.testing.assert_allclose(atoms.sum() * 16 * units.m_p.in_units("g"), expected, rtol=1e-6, atol=0)
