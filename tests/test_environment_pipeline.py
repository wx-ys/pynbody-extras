"""Joint scientific measurements in a mixed-family pipeline."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import InMemoryResultStore, ValueCodec
from pynbodyext.filters import Ellipsoid, FamilyFilter
from pynbodyext.properties import (
    CenPos,
    CenterOffset,
    ChemicalEvolution,
    ColumnDensity,
    HaloEquilibrium,
    ImageClumps,
    MagneticDiagnostics,
    NeighbourDensity,
    ParticleClumps,
    PPVCube,
    ProjectedKinematics,
    SatelliteEnvironment,
    Sightline,
    SpectroscopicTemperature,
    Turbulence,
    VelocityStructureFunction,
    XRayBands,
    ppv_spectrum,
    xray_band_table,
)


@pytest.mark.parametrize(
    "measurement",
    [
        lambda edges: Sightline((0, 0, -1), (0, 0, 1), "n", velocity_edges=SimArray(edges, "m s^-1")),
        lambda edges: PPVCube(Bin1D("x", nbins=3) @ Bin1D("y", nbins=3), edges),
        lambda edges: HaloEquilibrium(SimArray(edges, "pc"), cosmic_baryon_fraction=0.16),
        lambda edges: VelocityStructureFunction(edges),
        lambda edges: ChemicalEvolution(edges, age_edges=edges),
        lambda edges: ParticleClumps("1 kpc", density_thresholds=edges),
        lambda edges: ProjectedKinematics(Bin1D("x", nbins=2) @ Bin1D("y", nbins=2), apertures=edges[1:]),
        lambda edges: SpectroscopicTemperature(min_temperature=1e6, radial_edges=edges),
        lambda edges: SpectroscopicTemperature(min_temperature=1e6, radial_edges=[0, 1], temperature_cuts=edges[1:]),
    ],
)
def test_replay_preserves_long_physical_axes(measurement):
    edges = np.linspace(0.0, 1000.0, 257)
    calc = measurement(edges)
    key = calc.signature_key
    edges[-1] = 10
    assert CalculatorBase.from_key(key).signature_key == key == calc.signature_key


def test_joint_pipeline_recovers_ambient_quantities_maps_and_spectra_from_store():
    sim = pynbody.new(gas=4, star=1, dm=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["mass"][:] = 1
    gas = sim.gas
    gas["pos"][:] = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    gas["vel"][:] = 2 * np.asarray(gas["pos"])
    gas["rho"] = SimArray([2, 2, 2, 2], "Msol kpc^-3")
    gas["smooth"] = SimArray(np.full(4, 0.25), "kpc")
    gas["cs"] = SimArray(np.ones(4), "km s^-1")
    gas["p"] = SimArray(np.full(4, 1.0e-12), "erg cm^-3")
    gas["temp"] = SimArray(np.full(4, 1.0e6), "K")
    gas["ne"] = SimArray(np.full(4, 1.0e-3), "cm^-3")
    gas["nH"] = SimArray(np.full(4, 1.0e-3), "cm^-3")
    gas["B"] = np.tile([0.0, 0.0, 2.0], (4, 1))
    sim.star["H"], sim.star["Fe"], sim.star["O"] = [0.7], [0.001], [0.01]
    view = FamilyFilter("gas") & Ellipsoid(2, 2, 2)
    aperture = Bin1D("x", edges=[-0.5, 0.5, 1.5]) @ Bin1D("y", edges=[-0.5, 0.5, 1.5, 2.5])
    model = xray_band_table([1.0e5, 1.0e7], [0.5, 2, 8], np.full((2, 2), 1.0e-23))
    cols = ColumnDensity(aperture, "nH").filter(view)
    obs = Pipeline(
        {
            "chemistry": ChemicalEvolution([0, 2]),
            "support": HaloEquilibrium([0, 0.5, 2], cosmic_baryon_fraction=0.16, pressure_field="p"),
            "ambient": SatelliteEnvironment("2 kpc"),
            "offset": CenterOffset(reference=CenPos("com").filter(FamilyFilter("star"))),
            "neighbors": NeighbourDensity(1).filter(view),
            "ppv": PPVCube(aperture, [-3, 0, 3]).filter(view),
            "spectrum": Sightline(
                (0, 0, -1),
                (0, 0, 2),
                "nH",
                velocity_edges=[-3, 0, 3],
                electron_field="ne",
                magnetic_field="B",
                magnetic_unit="uG",
            ).filter(view),
            "clumps": ParticleClumps("1.1 kpc").filter(view),
            "segments": ImageClumps("1 cm^-2", field="column_density", source=cols),
            "turbulence": Turbulence(neighbours=3).filter(view),
            "pairs": VelocityStructureFunction([0, 2]).filter(view),
            "xray": XRayBands(model, bins=aperture).filter(view),
            "magnetic": MagneticDiagnostics(magnetic_unit="uG").filter(view),
        }
    )
    store = InMemoryResultStore()
    first = obs.run(sim, store=store)
    saved = CalculatorBase.from_key(obs.signature_key).run(sim, store=store)
    assert saved.from_store and saved.store_ref == first.store_ref
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(saved.value))
    np.testing.assert_allclose(data["chemistry"]["iron_mass"], [0.001])
    np.testing.assert_allclose(data["support"]["enclosed_gas_mass"][-1], ppv_spectrum(data["ppv"]).sum())
    np.testing.assert_allclose(data["ambient"]["density"].in_units("Msol kpc^-3"), 2.0)
    np.testing.assert_allclose(data["offset"]["distance"], 0)
    np.testing.assert_allclose(data["neighbors"]["distance"], 1)
    np.testing.assert_allclose(data["clumps"]["mass"], [4.0])
    np.testing.assert_array_equal(data["segments"]["labels"], [[1, 1], [1, 0], [0, 0]])
    np.testing.assert_allclose(data["turbulence"]["divergence"], 6)
    assert data["pairs"]["count"][0] == 6
    ray = data["spectrum"]
    np.testing.assert_allclose(ray["velocity_column"].sum(), ray["dispersion_measure"].in_units("cm^-2"))
    np.testing.assert_allclose(ray["rotation_measure"], 0.812 * 2 * float(ray["dispersion_measure"]))
    np.testing.assert_allclose(data["magnetic"]["plasma_beta"], 2 * np.pi)
    np.testing.assert_allclose(data["xray"]["hardness_ratio"][0, 0], 0.6)
