"""Public pipeline linking a stellar time window and simultaneous gas observations."""

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    ColumnDensity,
    CoveringFraction,
    GasProjection,
    MassLoading,
    PlanarTransport,
    ProjectedKinematics,
    SpectroscopicTemperature,
    StarFormationHistory,
    StarFormationLaw,
    StarFormationRate,
)


def test_feedback_pipeline_replays_both_families_and_uses_physical_map_units():
    sim = pynbody.new(gas=2, star=2)
    sim.properties["time"] = SimArray(1.0, "Gyr")
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "kpc Gyr^-1", "Msol"
    gas, stars = sim.gas, sim.star
    gas["pos"][:] = [[-1, 0, 1], [1, 0, -1]]
    stars["pos"][:] = [[-1, 0, 0], [1, 0, 0]]
    gas["vz"][:] = [3, -4]
    stars["vz"][:] = [2, -2]
    gas["mass"][:] = [2e7, 1e7]
    stars["mass"][:] = [8e6, 9e6]
    stars["birth_mass"] = SimArray([1e7, 1e7], "Msol")
    stars["tform"] = SimArray([0.3, 0.95], "Gyr")
    gas["temp"] = SimArray([1e7, 2e7], "K")
    gas["rho"] = SimArray([2e7, 1e7], "Msol kpc^-3")
    gas["ne"] = SimArray([1e-3, 2e-3], "cm^-3")
    gas["nH"] = SimArray([1e-3, 1e-3], "cm^-3")
    gas["band"] = SimArray([1e-23, 2e-23], "erg cm^3 s^-1")

    grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-1, 1])
    rate = StarFormationRate("100 Myr", mass_field="birth_mass")
    wind = PlanarTransport([0.5, 1.5], direction="outflow").filter(FamilyFilter("gas"))
    feedback = MassLoading(source=Pipeline({"sfr": rate, "outflow": wind}))
    columns = ColumnDensity(grid, "nH").filter(FamilyFilter("gas"))
    measurement = Pipeline(
        {
            "history": StarFormationHistory([0, 0.7, 1], mass_field="birth_mass"),
            "law": StarFormationLaw(grid, mass_field="birth_mass"),
            "feedback": feedback,
            "motion": ProjectedKinematics(grid).filter(FamilyFilter("star")),
            "coverage": CoveringFraction("1e17 cm^-2", [0, 3], source=columns),
            "hot": SpectroscopicTemperature(grid, min_temperature=1e7, xray_coefficient_field="band").filter(
                FamilyFilter("gas")
            ),
            "band": GasProjection(grid, xray_coefficient_field="band").filter(FamilyFilter("gas")),
        }
    )
    replay = CalculatorBase.from_key(measurement.signature_key)
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(replay(sim)))
    np.testing.assert_allclose(result["law"]["sfr"].sum(), 0.1)
    np.testing.assert_allclose(result["history"]["recent_sfr"][2], result["feedback"]["sfr"])
    np.testing.assert_allclose(result["feedback"]["mass_loading"], [[1]])
    np.testing.assert_allclose(result["motion"]["apertures"]["lambda_r"], [1])
    np.testing.assert_allclose(result["coverage"]["covering_fraction"], [1])
    np.testing.assert_allclose(result["hot"]["xray_luminosity"], result["band"]["xray_luminosity"])
    np.testing.assert_allclose(result["hot"]["spectroscopic_temperature"], [[1e7], [2e7]])
