"""Check the scalar gas query examples against a one-cell physical model."""

import doctest
import inspect

import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.extensions.bin_derived.gas_maps import GasProjectionQueries


@pytest.mark.parametrize(
    "name", ["optical_depth", "compton_y", "ksz_delta_t_over_t", "xray_luminosity", "xray_surface_brightness"]
)
def test_scalar_gas_map_examples(name):
    doc = inspect.getdoc(getattr(GasProjectionQueries, name))
    assert "Notes\n-----" in doc and "Examples\n--------" in doc
    gas = pynbody.new(gas=1)
    gas["pos"].units, gas["vel"].units, gas["mass"].units = "cm", "km s^-1", "g"
    gas["pos"][:] = [[0.5, 0.5, 0]]
    gas["vz"][:] = [30]
    gas["mass"][:] = [4]
    gas["rho"] = SimArray([2], "g cm^-3")
    gas["ne"] = SimArray([3], "cm^-3")
    gas["temp"] = SimArray([1e6], "K")
    gas["nH"] = SimArray([2], "cm^-3")
    gas["band"] = SimArray([2], "erg cm^3 s^-1")
    gas["epsilon"] = SimArray([12], "erg s^-1 cm^-3")
    grid = (Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 2]))(gas)
    test = doctest.DocTestParser().get_doctest(doc, {"grid": grid}, name, __file__, 0)
    outcome = doctest.DocTestRunner().run(test)
    assert outcome.failed == 0 and outcome.attempted >= 4
