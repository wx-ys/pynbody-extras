"""Trace conserved particle species through shared grids, recipes and filament budgets."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    FilamentProfile,
    FilamentSkeleton,
    FilamentTransport,
    HydrogenPartition,
    ParticleDeposit,
)


def _bins():
    x, y, z = [Bin1D(key, edges=np.arange(-3.5, 4)) for key in "xyz"]
    return z @ x @ y


def _split():
    return HydrogenPartition("neutral", hydrogen_fraction=0.7, molecular="stored", molecular_fraction="mol")


@pytest.mark.parametrize("method", ["ngp", "cic", "sph"])
def test_species_mass_grid_and_weighted_velocity_replay_on_same_selection(method):
    sim = pynbody.new(gas=3, dm=1)
    sim["pos"] = SimArray([[0, 0, 0], [0.3, 0.1, 0], [1, 1, 0], [0, 0, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 4.0, 8.0, 100.0], "Msol")
    sim["vel"] = SimArray([[2, 0, 1], [-1, 2, -3], [1, 1, 4], [0, 0, 200]], "km s^-1")
    gas = sim.gas
    gas["rho"] = SimArray(np.ones(3), "Msol kpc^-3")
    gas["smooth"] = SimArray([0.6, 0.7, 0.4], "kpc")
    gas["neutral"] = np.array([0.75, 0.5, 0.75])
    gas["mol"] = np.array([0.25, 0.375, 0.75])
    gas["reference"] = SimArray([0.35, 0.35, 0.0], "Msol")
    hi = _split().field("mHI")
    bins = _bins()
    plan = Pipeline(
        {
            "mass": ParticleDeposit(bins, hi, method=method, field_units="kg"),
            "velocity": ParticleDeposit(bins, "vel", method=method, weight_field=hi),
        }
    ).filter(FamilyFilter("gas"))
    result = CalculatorBase.from_key(plan.signature_key)(sim)
    expected = ParticleDeposit(bins, "vel", method=method, weight_field="reference")(gas)
    mass = result["mass"]["values"]
    assert mass.units == "kg"
    np.testing.assert_allclose(mass.in_units("Msol").sum(), 0.7)
    np.testing.assert_allclose(mass.in_units("Msol"), expected["weight"], atol=1e-15)
    for key in ("values", "weight"):
        np.testing.assert_allclose(result["velocity"][key], expected[key], equal_nan=True)
    assert "mHI" not in gas.keys()


def test_hydrogen_components_close_on_fixed_sections_without_double_counting_molecules():
    points = np.indices((7,) * 3).reshape(3, -1).T - 3
    x, y, z = points.T
    sim = pynbody.new(gas=len(points))
    sim["pos"] = SimArray(points.astype(float), "kpc")
    sim["vel"] = SimArray(np.column_stack((-x - y, x - y, 2 + z / 4)), "km s^-1")
    sim["mass"] = SimArray(np.where((x == 0) & (y == 0), 5.0, 1.0), "Msol")
    sim["rho"] = SimArray(np.ones(len(points)), "Msol kpc^-3")
    sim["neutral"] = 0.6 + 0.03 * z
    sim["mol"] = 0.1 + 0.02 * x
    bins, partition = _bins(), _split()
    skeleton = FilamentSkeleton(3.0, source=ParticleDeposit(bins))
    velocity = ParticleDeposit(bins, "vel", weight_field="mass")
    plans = {}
    for name in ("mH", "mHI", "mHII", "mH2"):
        inputs = skeleton & ParticleDeposit(bins, partition.field(name)) & velocity
        # The species selector already publishes its mass under the field name.
        plans[name + "_flux"] = FilamentTransport(1.0, source=inputs)
        plans[name + "_profile"] = FilamentProfile([0, 0.5, 1.0], source=inputs)
    run = CalculatorBase.from_key(Pipeline(plans).signature_key).run(sim)
    result = run.value
    assert run.named["mH"] is not run.named["mH_flux"]
    parts = ("mHI", "mHII", "mH2")
    np.testing.assert_allclose(
        sum(np.asarray(result[name + "_profile"]["line_mass"]) for name in parts), result["mH_profile"]["line_mass"]
    )
    for face, sign in (("disk", 1), ("side", -1)):
        reference = result["mH_flux"][face]
        assert np.all(reference["mass"]["coverage"] > 0.999999)
        assert np.all(sign * np.asarray(reference["mass"]["net"]) > 0)
        for key in ("mass", "momentum", "angular_momentum", "spin", "kinetic"):
            total = np.asarray(reference[key]["net"])
            actual = sum(np.asarray(result[name + "_flux"][face][key]["net"]) for name in parts)
            np.testing.assert_allclose(actual, total, rtol=1e-13, atol=1e-13 * np.abs(total).max())


@pytest.mark.parametrize("which", ["field", "weight_field"])
def test_species_inputs_require_aligned_particle_masses(which):
    bins = _bins()
    model = _split()
    with pytest.raises(ValueError, match="mass"):
        ParticleDeposit(bins, **{which: model.field("nHI")})
    with pytest.raises(ValueError, match="selection"):
        ParticleDeposit(bins, **{which: model.field("mHI").filter(FamilyFilter("gas"))})
