"""Half-open gas phases and spherical baryon and hydrostatic budgets."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ValueCodec
from pynbodyext.properties import CGMProfile, HaloEquilibrium


@pytest.fixture
def halo():
    s = pynbody.new(gas=5, dm=2, star=1)
    s.properties.update(a=0.5, h=0.25)
    s["pos"].units, s["mass"].units = "kpc a h^-1", "Msol"
    s.dm["x"][:] = [0, 1]
    s.dm["mass"][:] = [10, 10]
    s.star["x"][:] = [0.5]
    s.star["mass"][:] = [1]
    g = s.gas
    g["x"][:] = [0.25, 0.5, 1.75, 2.25, 4]
    g["mass"][:] = [1, 2, 3, 4, 5]
    g["rho"] = SimArray([2.0, 2, 2, 2, 2], "Msol kpc^-3")
    g["pressure"] = SimArray([9.0, 9.0, 7.0, 4.0, 3.0], "Msol kpc^-1 Gyr^-2")
    g["temp"] = SimArray([1.0, 2, 1, 3, 1], "1e5 K")
    g["ne"] = SimArray([1.0, 2, 1, 0, 4], "cm^-3")
    g["nH"] = SimArray([2.0, 1, 1, 1, 1], "cm^-3")
    g["tcool"] = SimArray([100.0, 200, 300, 400, 500], "Myr")
    g["u"] = SimArray([10.0, 20, 30, 40, 50], "km^2 s^-2")
    g["loss"] = SimArray([1.0, 0, -1, 10, 30], "km^2 s^-2 Gyr^-1")
    return s


def shells():
    return Bin1D("r", edges=[0, 1, 2, 4], include_rightmost=False)


def saved(plan, sim):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(CalculatorBase.from_key(plan.signature_key)(sim)))


def test_equilibrium_keeps_upper_edge_and_midpoint_masses_separate(halo):
    plan = shells()
    options = {"cosmic_baryon_fraction": 0.2, "pressure_field": "pressure", "cooling_time_field": "tcool"}
    q = plan.queries.equilibrium(**options)
    original = HaloEquilibrium([0, 1, 2, 4], **options)(halo)
    measured = saved(plan.select(*vars(q).values()), halo)
    for name in get_type_hints(type(q)):
        np.testing.assert_allclose(measured[getattr(q, name)], original[name])
    np.testing.assert_allclose(measured[q.radius].in_units("kpc"), [1, 3, 6])
    np.testing.assert_allclose(measured[q.enclosed_mass], [14, 27, 31])
    np.testing.assert_allclose(measured[q.midpoint_mass], [11, 24, 31])
    np.testing.assert_allclose(measured[q.pressure_gradient], [-1, -1, -1])
    np.testing.assert_allclose(measured[q.baryon_retention], np.array([4, 7, 11]) / np.array([14, 27, 31]) / 0.2)
    np.testing.assert_allclose(
        measured[q.free_fall_time], plan(halo)[plan.queries.free_fall(definition="local").free_fall_time]
    )


def test_cgm_each_phase_is_a_distinct_scalar_query(halo):
    plan = shells()
    opts = {"temperature_cuts": ["2e5 K"], "cooling_rate_field": "loss"}
    q = plan.queries.cgm(**opts)
    assert q == plan.queries.cgm(temperature_cuts=SimArray([200], "1000 K"), cooling_rate_field="loss")
    data = CGMProfile([0, 1, 2, 4], **opts)(halo.gas)
    grid = plan(halo).gas
    for index, phase in enumerate(q.phases):
        for name in get_type_hints(type(phase)):
            np.testing.assert_allclose(grid[getattr(phase, name)], data[name][:, index])
    cold, hot = q.phases
    detached = saved(plan.select(hot.mass, cold.count, hot.cooling_time), halo.gas)
    np.testing.assert_allclose(detached[hot.mass], [2, 0, 4])
    np.testing.assert_allclose(detached[cold.count], [1, 1, 0])
    np.testing.assert_allclose(detached[hot.cooling_time].in_units("Gyr"), [np.nan, np.nan, 4])
    with pytest.raises(KeyError):
        _ = detached[cold.mass]


def test_only_half_open_spherical_grids_and_supplied_inputs(halo):
    plan = shells()
    with pytest.raises(ValueError):
        plan.queries.equilibrium(cosmic_baryon_fraction=0)
    with pytest.raises(ValueError):
        plan.queries.cgm(temperature_cuts=[2, 1])
    with pytest.raises(ValueError):
        plan.queries.cgm(cooling_rate_field="loss", cooling_time_field="tcool")
    q = plan.queries.cgm().phases[0]
    with pytest.raises(ValueError, match="gas"):
        _ = plan(halo)[q.mass]
    with pytest.raises(ValueError):
        _ = plan(halo.gas)[q.cooling_time]
    for bad in (Bin1D("r", edges=[0, 1, 2]), Bin1D("rxy", edges=[0, 1, 2], include_rightmost=False)):
        with pytest.raises((KeyError, ValueError)):
            _ = bad(halo.gas)[q.mass]


def test_empty_shell_breaks_derivative_and_gasless_halo_keeps_gravity(halo):
    plan = Bin1D("r", edges=[0, 1, 2, 2.1, 4], include_rightmost=False)
    q = plan.queries.equilibrium(cosmic_baryon_fraction=0.2, pressure_field="pressure")
    np.testing.assert_array_equal(np.isnan(plan(halo)[q.hydrostatic_mass]), [False, False, True, True])
    dark = plan(halo.dm)
    np.testing.assert_allclose(dark[q.baryon_retention], 0)
    assert np.isnan(dark[q.pressure]).all()


def test_real_gadget_gas_phase_mass_budget_matches_mixed_halo(subfind):
    family = subfind.gas
    family["halo_test_ne"] = SimArray(np.full(len(family), 1e-2), "cm^-3")
    family["halo_test_nh"] = SimArray(np.full(len(family), 1e-3), "cm^-3")
    h = subfind.halos()[0]
    r = np.asarray(h["r"])
    edges = np.quantile(r, [0.05, 0.33, 0.66, 0.95])
    sphere = Bin1D("r", edges=edges, include_rightmost=False)
    eq = sphere.queries.equilibrium(cosmic_baryon_fraction=0.16, mean_molecular_weight=0.6)
    cgm = sphere.queries.cgm(
        temperature_cuts=["1e5 K", "1e6 K"], electron_field="halo_test_ne", hydrogen_field="halo_test_nh"
    )
    grid = sphere(h)
    masses = sum(np.asarray(grid.gas[phase.mass]) for phase in cgm.phases)
    np.testing.assert_allclose(masses, grid[eq.gas_mass].in_units("Msol"), rtol=1e-9)
    gas_r = np.asarray(h.gas["r"])
    mass = np.asarray(h.gas["mass"].in_units("Msol"), dtype=float)
    independent = [mass[(gas_r >= lo) & (gas_r < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    np.testing.assert_allclose(masses, independent, rtol=1e-6)
