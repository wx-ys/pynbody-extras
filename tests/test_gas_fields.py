"""Gas volumes and optional supplied fields must share the active snapshot context."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.util._particle_fields import gas_scalar, gas_volume


def test_volume_uses_physical_units_on_repeated_indices():
    sim = pynbody.new(gas=3, star=1)
    sim.properties.update(a=0.5, h=0.25)
    sim["mass"] = SimArray([1.0, 2, 3, 4], "g h^-1")
    sim.gas["rho"] = SimArray([2.0, 1.0, 4.0], "g cm^-3 h^2 a^-3")
    np.testing.assert_allclose(gas_volume(sim.gas[[1, 0, 1]]), [16, 4, 16])
    with pytest.raises(ValueError, match="gas"):
        gas_volume(sim)
    sim.gas["rho"][1] = 0
    with pytest.raises(ValueError, match="rho"):
        gas_volume(sim.gas)


def test_ion_density_cannot_be_inferred_from_a_fraction_or_missing_field(monkeypatch):
    gas = pynbody.new(gas=2)
    gas["ne"] = SimArray([1.0, 2.0], "1")
    with pytest.raises(UnitsException):
        gas_scalar(gas, "ne", "cm^-3")
    monkeypatch.setattr(gas, "_derive_array", lambda *args: pytest.fail("unexpected model evaluation"))
    with pytest.raises(KeyError, match="temp"):
        gas_scalar(gas, "temp", "K")
    assert not gas.lazy_derive_off


def test_one_gas_pipeline_preserves_total_emission_across_shells_and_pixels():
    from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
    from pynbodyext.calculate.store.base import ValueCodec
    from pynbodyext.filters import FamilyFilter
    from pynbodyext.properties import (
        CGMProfile,
        GasProjection,
        ParticleSample,
        RadialTransport,
        gas_projection_image,
        particle_trajectories,
    )

    sim = pynbody.new(gas=3, star=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    gas = sim.gas
    gas["iord"] = np.array([8, 3, 7])
    gas["pos"][:] = [[0.2, 0, 0], [1, -2, 0], [-2, 0, 3]]
    gas["mass"][:] = [1, 2, 3]
    gas["temp"] = SimArray([1e4, 1e5, 1e6], "K")
    gas["rho"] = SimArray([2, 1, 3], "Msol kpc^-3")
    gas["ne"] = SimArray([1, 2, 3], "cm^-3")
    gas["nH"] = SimArray([2, 1, 2], "cm^-3")
    gas["band"] = SimArray([1e-23] * 3, "erg cm^3 s^-1")
    grid = Bin1D("x", edges=[-3, 0, 3]) @ Bin1D("y", edges=[-3, -1, 1, 3])
    calc = Pipeline(
        {
            "shell": CGMProfile([0, 2, 4], temperature_cuts=[1e5]),
            "flow": RadialTransport([0, 2, 4], temperature_cuts=[1e5]),
            "sky": GasProjection(grid, xray_coefficient_field="band"),
            "sample": ParticleSample([7, 8], fields={"temp": "K"}),
        }
    ).filter(FamilyFilter("gas"))
    recipe = CalculatorBase.from_key(calc.signature_key)
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(recipe.run(sim).value))
    for name in ("radial_edges", "temperature_cuts"):
        np.testing.assert_array_equal(data["shell"][name], data["flow"][name])
    image = gas_projection_image(data["sky"], "xray_luminosity")
    assert image.shape == (3, 2)
    assert image.data.sum() == pytest.approx(np.sum(data["shell"]["emission_measure"]).item() * 1e-23)
    tracks = particle_trajectories({2: data["sample"]})
    np.testing.assert_allclose(tracks.fields["temp"], [[1e6, 1e4]])
