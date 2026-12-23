"""Run measured and deferred profile examples on the same centred pair."""

import doctest
import inspect

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate.bins.profiles import GridProfilePlan, GridProfiles, ProfileData, ProfilePlan


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        (ProfileData, "from_columns"),
        (ProfileData, "y"),
        *((owner, key) for owner in (ProfileData, ProfilePlan) for key in ("fit", "abundance_gradient")),
        *((owner, key) for owner in (GridProfiles, GridProfilePlan) for key in ("spin_angle", "select")),
    ],
)
def test_profile_member_examples(owner, name):
    doc = inspect.getdoc(getattr(owner, name))
    assert "Notes\n-----" in doc
    sim = pynbody.new(star=2)
    sim["pos"].units, sim["mass"].units, sim["vel"].units = "kpc", "Msol", "km s^-1"
    sim["x"][:] = [0.5, 1.5]
    sim["vy"][:] = [1, -1]
    sim["mass"][:] = [2, 4]
    sim["O"] = np.array([0.01, 0.1])
    sim["H"] = np.full(2, 0.5)
    examples = doc.split("Examples\n--------", 1)[1]
    test = doctest.DocTestParser().get_doctest(examples, {"sim": sim}, name, __file__, 0)
    outcome = doctest.DocTestRunner().run(test)
    assert outcome.attempted >= 3 and outcome.failed == 0
