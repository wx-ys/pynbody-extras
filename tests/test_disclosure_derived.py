"""Exercise each derived example against its actual registration on a small galaxy."""

import doctest
import json
from pathlib import Path

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import disclose

DERIVED = json.loads(Path("docs/agent/registries.json").read_text(encoding="utf-8"))["derived"]


@pytest.fixture(scope="module")
def sim():
    s = pynbody.new(gas=4, star=4)
    s["pos"].units = "kpc"
    s["mass"] = SimArray(np.arange(1.0, 9.0), "Msol")
    s["smooth"] = SimArray(np.full(8, 0.1), "kpc")
    s["vel"].units = "km s^-1"
    for pop in (s.gas, s.star):
        pop["x"][:] = [0.2, 0.7, 1.5, 2.6]
        pop["y"][:] = [0.3, -0.2, 0.1, -0.1]
        pop["vy"][:] = [1, 2, -3, 2]
        pop["vz"][:] = [2, 3, -1, 2]
    s.star["blue"] = np.arange(1.0, 5.0)
    s.star["tform"] = SimArray([0.2, 0.9, 0.95, 1.0], "Gyr")
    s.star["massform"] = SimArray([1.0, 2.0, 3.0, 4.0], "Msol")
    s.gas["iord"] = np.arange(4)
    s.gas["rho"] = SimArray([1.0, 2.0, 3.0, 4.0], "Msol kpc^-3")
    s.gas["temp"] = SimArray([1e5, 1e6, 2e6, 3e6], "K")
    s.gas["u"] = SimArray([5.0, 6.0, 7.0, 8.0], "km^2 s^-2")
    s.gas["cs"] = SimArray([1.0, 2.0, 3.0, 4.0], "km s^-1")
    s.gas["ne"] = SimArray([1.0, 2.0, 3.0, 4.0], "cm^-3")
    s.gas["nH"] = SimArray([2.0, 2.0, 2.0, 2.0], "cm^-3")
    s.gas["emission"] = SimArray([1.0, 2.0, 3.0, 4.0], "erg cm^-3 s^-1")
    s.gas["tcool"] = SimArray([1.0, 2.0, 3.0, 4.0], "Gyr")
    s.gas["instant"] = SimArray([0.0, 1.0, 2.0, 3.0], "Msol yr^-1")
    s.gas["O"] = np.full(4, 0.01)
    s.gas["O_II"] = np.full(4, 0.004)
    s.gas["H"] = np.full(4, 0.7)
    return s


def test_builtin_derived_documentation_targets_live_columns():
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY

    assert len(DERIVED) >= 164
    assert set(DEFAULT_REGISTRY.derived_definitions()) >= DERIVED.keys()
    assert set(disclose(kind="derived", include_hidden=True)) == {"binnd/derived/" + n for n in DERIVED}


@pytest.mark.parametrize("name", DERIVED)
def test_derived_example_measures_the_named_column(name, sim):
    if name == "vcirc":
        from native_helpers import require_native

        require_native()
    material = {h: disclose("binnd/derived/" + name, section=h)["content"] for h in ("Notes", "Examples")}
    assert set(material) == {"Notes", "Examples"}
    assert len(material["Notes"]) >= 60
    example = material["Examples"]
    parser = doctest.DocTestParser()
    prompts = parser.get_examples(example)
    assert len(prompts) >= 5 and prompts[-1].source.startswith("assert ")
    assert all(p.want == "" and not p.options for p in prompts)
    scope = {"sim": sim}
    exec(compile("".join(p.source for p in prompts), name, "exec"), scope)
    grid, key = scope["grid"], scope["key"]
    info = grid.queries.describe(key)
    assert info["available"]
    assert info["name"].partition("(")[0] == name
    if DERIVED[name]["hidden"]:
        assert not isinstance(key, str)
    value = scope["value"]
    assert np.isfinite(value).any()
    if name == "count":
        np.testing.assert_array_equal(value, [4, 2, 2])
    if name == "cgm_mass_fraction":
        np.testing.assert_allclose(value[1:], 1.0)
    if name == "abundance_source_fraction":
        np.testing.assert_allclose(value, 0.4)
    if name == "equilibrium_enclosed_mass":
        np.testing.assert_allclose(value[-1], 36.0)
    if name == "rotation_enclosed_mass":
        np.testing.assert_allclose(value[0], sim.star["mass"][0] + sim.gas["mass"][0])
    if name == "A2":
        # The last two stellar rings contain one off-axis particle each.
        np.testing.assert_allclose(value[1:], 1.0)
    if name == "pattern_speed2":
        pos = np.asarray(sim.star["pos"])[2:, :2]
        vy = np.asarray(sim.star["vy"])[2:]
        np.testing.assert_allclose(value[1:], pos[:, 0] * vy / (pos**2).sum(axis=1))
