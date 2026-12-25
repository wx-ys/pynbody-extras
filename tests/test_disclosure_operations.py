"""Execute operation examples without a snapshot file or live registration changes."""

import doctest

import pytest

from pynbodyext import disclose


def operation_sections(group, name, metadata):
    return {h: disclose(f"registry/{group}/{name}", section=h)["content"] for h in ("Notes", "Examples")}


def _cases():
    for key in disclose("registry", compact=True, include_hidden=True):
        _, group, name = key.split("/")
        # Public Post examples use their own fixtures. Test all adapter examples here.
        if group == "derived" or group == "posts" and "entry" in disclose(key, level=2):
            continue
        yield pytest.param(group, name, disclose(key, level=2)["details"], id=group + "/" + name)


@pytest.mark.parametrize(("group", "name", "metadata"), _cases())
def test_operation_examples_are_executable_and_specific(group, name, metadata):
    sections = operation_sections(group, name, metadata)
    assert set(sections) == {"Notes", "Examples"}
    assert len(sections["Notes"].split()) >= 12
    source = sections["Examples"]
    test = doctest.DocTestParser().get_doctest(source, {}, name, group, 0)
    assert len(test.examples) >= 3 and "assert" in test.examples[-1].source
    if group == "query_factories":
        assert f".queries.{name}(" in source and "available" in source
    if group in {"statistics", "transforms"}:
        assert "." + name in source
    if group == "posts":
        assert name in source
    outcome = doctest.DocTestRunner().run(test)
    assert outcome.failed == 0 and outcome.attempted == len(test.examples)


def test_distinguish_weighted_interpolation_and_lower_inverse_cdf():
    median = operation_sections("statistics", "median", {})
    icdf = operation_sections("statistics", "icdf50", {})
    assert "interpolat" in median["Notes"]
    assert "cumulative" in icdf["Notes"]
    assert median["Examples"] != icdf["Examples"]
