"""Execute member examples on the two-cell ray and three-bin profile they describe."""

import doctest
import inspect

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import View, VolumeData
from pynbodyext.calculate.bins.profiles import ProfileData
from pynbodyext.util.camera import Camera


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        *(
            (View, name)
            for name in (
                "percentile median rms skewness integral mean variance std weight_integral "
                "minimum maximum peak_depth coverage"
            ).split()
        ),
        *((VolumeData, name) for name in ("gradient", "slice", "project")),
        *((ProfileData, name) for name in ("valid", "gaps")),
    ],
)
def test_reduction_examples(owner, name):
    doc = inspect.getdoc(getattr(owner, name))
    assert "Notes\n-----" in doc
    examples = doc.split("Examples\n--------", 1)[1]
    grid = VolumeData.from_arrays(
        {"rho": [[[1.0, 3.0]]], "temp": [[[10.0, 30.0]]]},
        edges=([0, 1], [0, 1], [0, 1, 2]),
        units={"rho": "Msol kpc^-3", "temp": "K"},
    )
    camera = Camera([0.5, 0.5, 1], [0, 0, 1], 1, 2, 1)
    profile = ProfileData(
        x=SimArray([0.5, 1.5, 3.5], "kpc"),
        lower=SimArray([0.0, 1.0, 3.0], "kpc"),
        upper=SimArray([1.0, 2.0, 4.0], "kpc"),
        columns={"mass": SimArray([2.0, np.nan, 5.0], "Msol")},
        axis="r",
        provenance={},
        context={},
    )
    namespace = {"camera": camera, "grid": grid, "profile": profile}
    test = doctest.DocTestParser().get_doctest(examples, namespace, name, __file__, 0)
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0 and result.attempted > 0
