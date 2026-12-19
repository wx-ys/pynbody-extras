"""Columns from physical densities and mass fractions on unequal pixels."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties.columns import ColumnDensity, CoveringFraction, covering_fraction
from pynbodyext.properties.observables import gas_projection_image


@pytest.fixture
def cloud():
    sim = pynbody.new(gas=4, dm=1)
    sim["pos"].units, sim["mass"].units = "cm", "g"
    gas = sim.gas
    gas["pos"][:] = [[0.2, 0, 1], [0.5, 0.4, -3], [2, 0.2, -1], [9, 2, 1]]
    gas["mass"][:] = [4, 3, 4, 10]
    gas["rho"] = SimArray([2, 3, 1, 2], "g cm^-3")
    gas["ion"] = SimArray([3, 2, 1, 6], "cm^-3")
    gas["temp"] = SimArray([1, 2, 1, 3], "1e5 K")
    gas["O"] = np.array([0.2, 0.3, 0.1, 0.4])
    gas["frac"] = SimArray([0.5, 0, 1, 1], "1")
    return sim


def grid():
    return Bin1D("x", edges=[0, 1, 3]) @ Bin1D("y", edges=[-1, 1, 3])


def test_column_conserves_particles_and_resolves_phases(cloud):
    calc = ColumnDensity(grid(), "ion", temperature_cuts=["2e5 K"]).filter(FamilyFilter("gas"))
    replay = CalculatorBase.from_key(calc.signature_key)
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(replay(cloud)))
    np.testing.assert_allclose(result["column_density"].in_units("cm^-2"), [[4, 0], [1, 0]])
    np.testing.assert_array_equal(result["count"], [[2, 0], [1, 0]])
    np.testing.assert_allclose(result["phase_columns"], [[[3, 1], [0, 0]], [[1, 0], [0, 0]]])
    np.testing.assert_allclose(result["phase_columns"].sum(axis=2), result["column_density"])
    assert np.sum(result["column_density"] * result["pixel_area"].in_units("cm^2")).item() == pytest.approx(12)
    np.testing.assert_allclose(gas_projection_image(result, "column_density").data, [[4, 1], [0, 0]])


def test_mass_route_needs_no_rho_and_ion_states_recover_element(cloud):
    gas = cloud.gas
    del gas["rho"]
    gas["rest"] = 1.0 - np.asarray(gas["frac"])

    def column(field=None):
        return ColumnDensity(grid(), element_field="O", atomic_mass="16 m_p", ion_fraction_field=field)(gas)[
            "column_density"
        ]

    np.testing.assert_allclose(column("frac") + column("rest"), column())
    np.testing.assert_allclose(np.asarray(column("frac")) * units.m_p.in_units("g") * 16, [[0.2, 0], [0.1, 0]])


def test_area_weighted_thresholds_sectors_and_observation_mask(cloud):
    calc = ColumnDensity(grid(), "ion")
    source = calc(cloud.gas)
    # All pixels lie within 4 cm. A true zero contributes to the observed area.
    cover = CoveringFraction("2 cm^-2", ["0 cm", "4 cm", "5 cm"], source=calc)
    result = CalculatorBase.from_key(cover.signature_key)(cloud.gas)
    np.testing.assert_allclose(result["covering_fraction"], [1 / 6, np.nan])
    np.testing.assert_allclose(result["valid_area"].in_units("cm^2"), [12, 0])
    np.testing.assert_allclose(result["covered_area"].in_units("cm^2"), [2, 0])
    mask = np.array([[True, False], [True, False]])
    result = covering_fraction(source, 2, ["0 cm", "4 cm"], mask=mask)
    np.testing.assert_allclose(result["covering_fraction"], [1 / 3])
    result = covering_fraction(source, 0.5, ["0 cm", "4 cm"], pa_deg=0, half_angle_deg=20)
    np.testing.assert_allclose(result["covering_fraction"], [1])
    assert covering_fraction(source, 0, ["0 cm", "4 cm"])["covering_fraction"][0] == 1
    with pytest.raises(ValueError, match="mask"):
        covering_fraction(source, 2, [0, 1], mask=np.ones((2, 3), dtype=bool))


def test_bad_fractions_and_number_fields_do_not_trigger_ion_models(cloud, monkeypatch):
    gas = cloud.gas
    gas["frac"][-1] = 1.1
    with pytest.raises(ValueError, match="fraction"):
        ColumnDensity(grid(), element_field="O", atomic_mass="16 m_p", ion_fraction_field="frac")(gas)
    with pytest.raises(units.UnitsException):
        ColumnDensity(grid(), "O")(gas)
    monkeypatch.setattr(cloud, "_derive_array", lambda *_: pytest.fail("implicit ion model"))
    with pytest.raises(KeyError):
        ColumnDensity(grid(), "HI")(gas)
    with pytest.raises(ValueError, match="gas"):
        ColumnDensity(grid(), "ion")(cloud)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"number_field": "ion", "element_field": "O", "atomic_mass": 1},
        {"number_field": "ion", "ion_fraction_field": "frac"},
        {"element_field": "O"},
        {"element_field": "O", "atomic_mass": -1},
        {"number_field": "ion", "temperature_cuts": [0]},
    ],
)
def test_invalid_choices(cloud, kwargs):
    with pytest.raises(ValueError):
        ColumnDensity(grid(), **kwargs)(cloud.gas)


@pytest.mark.parametrize(
    "threshold,edges", [(-1, [0, 1]), (np.inf, [0, 1]), (2, [1, 0]), (2, [-1, 0]), (2, [0]), (2, [[0, 1]])]
)
def test_invalid_coverage(cloud, threshold, edges):
    with pytest.raises(ValueError):
        CoveringFraction(threshold, edges, source=ColumnDensity(grid(), "ion"))(cloud.gas)


def test_actual_gadget_oxygen_column_conserves_element_mass(subfind):
    gas = subfind.gas[np.arange(0, 1024, 2)]
    bins = Bin1D("x", nbins=8) @ Bin1D("y", nbins=7)
    data = ColumnDensity(bins, element_field="O", atomic_mass="16 m_p")(gas)
    oxygen = np.asarray(gas["mass"].in_units("g"), dtype=float) @ np.asarray(gas["O"], dtype=float)
    integrated = np.asarray(data["column_density"]) * np.asarray(data["pixel_area"].in_units("cm^2"))
    np.testing.assert_allclose(integrated.sum() * 16 * units.m_p.in_units("g"), oxygen, rtol=1e-6, atol=0)
