"""Evaluate the image plan examples on two square pixels containing 4 and 5 solar masses."""

import doctest
import inspect

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, ImagePlan


@pytest.mark.parametrize("operation", ["psf", "smooth", "noise", "gini", "m20", "isophote", "clumps"])
def test_image_plan_method_example(operation):
    member = getattr(ImagePlan, operation)
    doc = inspect.getdoc(member)
    assert "Notes\n-----" in doc and "Examples\n--------" in doc
    sim = pynbody.new(star=3)
    sim["pos"] = SimArray([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")
    axes = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    plan = axes["mass.sum"].image
    np.testing.assert_allclose(plan(sim).data, [[4.0, 5.0]])
    example = doctest.DocTestParser().get_doctest(doc, {"plan": plan, "sim": sim}, operation, __file__, 0)
    assert any(f"plan.{operation}(" in prompt.source for prompt in example.examples)
    result = doctest.DocTestRunner().run(example)
    assert result.failed == 0 and result.attempted >= 3
