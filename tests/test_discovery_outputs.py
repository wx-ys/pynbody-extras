"""Check what an analyst can read from each entry point in isolation."""

import doctest
import inspect

import numpy as np
from pynbody.array import SimArray

from pynbodyext.properties import chunked_profile, crossmatch_catalogues, iter_hdf5_particles


def _run_examples(entry):
    doc = inspect.getdoc(entry).split("Examples\n--------\n", 1)[1]
    case = doctest.DocTestParser().get_doctest(doc, {}, entry.__name__, inspect.getfile(entry), 0)
    result = doctest.DocTestRunner().run(case)
    assert result.failed == 0 and result.attempted == len(case.examples) > 0
    return doc


def test_hdf5_example_reaches_a_physical_mass_per_bin_without_preloaded_files():
    example = _run_examples(iter_hdf5_particles)
    assert "chunked_profile(" in example
    assert '["fields"]["mass"]["sum"]' in example
    assert '.in_units("Msol")' in example


def test_profile_discloses_unweighted_mass_and_distinguishes_the_weight_column():
    doc = inspect.getdoc(chunked_profile)
    returns = doc.split("Returns\n-------\n", 1)[1].split("See Also", 1)[0]
    assert '["fields"]["mass"]["sum"]' in returns
    assert '["weight"]' in returns and "weighted_sum" in returns
    assert "median" in doc
    assert '["fields"]["mass"]["sum"]' in _run_examples(chunked_profile)

    data = {"r": [0.5, 1.0, 2.0], "mass": SimArray([2.0, 3.0, 4.0], "Msol")}
    profile = chunked_profile([data], {"r": [0, 1, 2]}, fields=("mass",), weight_field="mass")
    mass = profile["fields"]["mass"]
    np.testing.assert_allclose(mass["sum"].in_units("Msol"), [2, 7])
    np.testing.assert_allclose(profile["weight"].in_units("Msol"), [2, 7])
    np.testing.assert_allclose(mass["weighted_sum"].in_units("Msol^2"), [4, 25])
    assert "median" not in mass


def test_matching_entry_shows_how_to_reject_ties_in_either_direction():
    doc = inspect.getdoc(crossmatch_catalogues)
    returns = doc.split("Returns\n-------\n", 1)[1].split("See Also", 1)[0]
    example = _run_examples(crossmatch_catalogues)
    for name in ("mutual_best", "left_tied", "right_tied"):
        assert name in returns
        assert f".{name}" in example
