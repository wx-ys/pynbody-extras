"""Run scientific member examples against an asymmetric synthetic projection."""

import doctest
import inspect

import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.image import ImageData
from pynbodyext.properties import CataloguePair, GasProjection, XRayBands


@pytest.mark.parametrize(
    "owner, name",
    [
        *[
            (ImageData, name)
            for name in (
                "x_centers",
                "y_centers",
                "pixel_size",
                "gini",
                "m20",
                "psf",
                "smooth",
                "noise",
                "clumps",
                "isophote",
            )
        ],
        (CataloguePair, "mutual_best"),
        (GasProjection, "image"),
        (XRayBands, "image"),
    ],
)
def test_scientific_member_examples(owner, name):
    doc = inspect.getdoc(getattr(owner, name))
    assert "Notes\n-----" in doc
    namespace = {}
    if owner in (GasProjection, XRayBands):
        gas = pynbody.new(gas=2)
        gas["pos"] = SimArray([[0.5, 0.5, 0], [1.5, 0.5, 0]], "kpc")
        gas["vel"] = SimArray([[0.0, 0.0, -10.0], [0.0, 0.0, 10.0]], "km s^-1")
        gas["mass"] = SimArray([1.0, 1.0], "Msol")
        gas["rho"] = SimArray([1.0, 1.0], "Msol kpc^-3")
        gas["temp"] = SimArray([1.0e7, 1.0e7], "K")
        for field in ("ne", "nH"):
            gas[field] = SimArray([1.0, 1.0], "cm^-3")
        namespace.update(gas=gas)
    test = doctest.DocTestParser().get_doctest(
        doc.split("Examples\n--------", 1)[1], namespace, name, inspect.getfile(owner), 0
    )
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0 and result.attempted > 0
