"""Check the stellar-bar API reference and execute its examples on a rigid disc."""

import doctest
import inspect
import re

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D, PeakBar, PeakBarResult
from pynbodyext.calculate.bins.profiles import GridProfilePlan, GridProfiles
from pynbodyext.extensions.properties.generic import PatternSpeed
from pynbodyext.properties import BarStructure, DehnenBar, DehnenResult, FourierModes, bar_structure

CALCULATORS = (FourierModes, BarStructure, DehnenBar, PatternSpeed)
RESULTS = (PeakBarResult, DehnenResult)
ENTRIES = (*CALCULATORS, bar_structure, PeakBar, GridProfiles.bar, GridProfilePlan.bar, *RESULTS)


def documented_names(section):
    """Read NumPy entries, including grouped names such as R0, Rm, R1."""
    entries = re.findall(r"^(\w+(?:, \w+)*) : .+\n    \S", section, re.MULTILINE)
    return {name for group in entries for name in group.split(", ")}


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda obj: obj.__qualname__)
def test_bar_reference_describes_public_contract(entry):
    doc = inspect.cleandoc(entry.__doc__ or "")
    summary, *blocks = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    sections = dict(zip(blocks[::2], blocks[1::2], strict=True))
    assert summary.split("\n", 1)[0].endswith(".")
    assert {"Notes", "See Also", "Examples"} <= sections.keys()
    if entry in RESULTS:
        assert documented_names(sections["Attributes"]) == set(entry.__annotations__)
    else:
        expected = set(inspect.signature(entry).parameters) - {"self"}
        assert documented_names(sections.get("Parameters", "")) == expected
        assert sections["Returns"].strip()
        if entry in CALCULATORS:
            assert ".run(sim).value" in sections["Returns"]


@pytest.fixture
def example_inputs():
    """Two coherent rings with A2 = 0.5 and pattern speed 30 km/s/kpc."""
    sim = pynbody.new(star=8)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    axes = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    xy = np.vstack((axes, 3 * axes))
    sim["pos"][:, :2] = xy
    sim["vel"][:, :2] = 30 * xy[:, ::-1] * [-1, 1]
    sim["mass"][:] = np.tile([3, 1, 3, 1], 2)
    return {"sim": sim, "rings": Bin1D("rxy", edges=[0, 2, 4])}


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda obj: obj.__qualname__)
def test_bar_examples_run_without_skips(entry, example_inputs):
    doc = inspect.cleandoc(entry.__doc__ or "")
    test = doctest.DocTestParser().get_doctest(doc, example_inputs, entry.__qualname__, inspect.getfile(entry), 0)
    assert test.examples
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0
    assert result.attempted == len(test.examples)
