"""Execute operation examples without a snapshot file or live registration changes."""

import doctest

import pytest

from scripts.disclosure_operations import operation_sections


def _cases():
    from scripts.build_disclosure import _api, _registries
    from scripts.disclosure_protocol import collect_declarations

    nodes = {}
    aliases = _api(nodes)
    _, declared = collect_declarations(nodes)
    _registries(nodes, aliases, declared)
    for path, node in nodes.items():
        if node["kind"] != "registration" or "section_owner" in node:
            continue
        _, group, name = path.split("/")
        if group != "derived":
            yield pytest.param(group, name, node["details"], id=group + "/" + name)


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
