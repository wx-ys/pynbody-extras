"""Check the source of each bin protocol and run its own example in isolation."""

import doctest
import inspect
import json
from pathlib import Path

import pytest

from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
from scripts.disclosure_docs import parse, validate
from scripts.disclosure_operations import operation_doc, operation_topics


def _cases():
    published = json.loads(Path("docs/agent/registries.json").read_text(encoding="utf-8"))
    for group in ("axes", "syntax", "statistics", "transforms", "image_views"):
        for token in published[group]:
            yield pytest.param(group, token, id=f"{group}/{token}")


@pytest.mark.parametrize(("group", "token"), _cases())
def test_owning_definition_explains_and_exercises_the_operation(group, token):
    doc, owner = operation_doc(group, token)
    assert doc and doc == inspect.cleandoc(owner.__doc__)
    assert owner.__module__.startswith("pynbodyext.")
    sections, diagnostics = parse(doc)
    assert not diagnostics
    assert not validate({"summary": doc.splitlines()[0], "sections": sections})
    assert "Notes" in sections
    example = sections["Examples"]
    if group in ("statistics", "transforms"):
        assert f".{token}" in example
    case = doctest.DocTestParser().get_doctest(example, {}, token, inspect.getfile(owner), 0)
    assert case.examples and "assert" in case.examples[-1].source
    result = doctest.DocTestRunner().run(case)
    assert result.failed == 0 and result.attempted == len(case.examples)


def test_new_statistic_and_replaced_transform_retain_their_own_docs(monkeypatch):
    from pynbodyext.calculate import statistic

    stats, pipeline = DEFAULT_REGISTRY.stat, DEFAULT_REGISTRY.pipeline
    monkeypatch.setattr(stats, "_classes", stats._classes.copy())
    monkeypatch.setattr(pipeline, "_transforms", pipeline._transforms.copy())
    monkeypatch.setattr(pipeline, "versions", pipeline.versions.copy())
    monkeypatch.setattr(pipeline, "on_override", None)

    @statistic(version=1)
    def fixture_range(values):
        """Compute the difference of extrema."""
        return values.max() - values.min()

    def replacement(values):
        """Preserve signs in the test transform."""
        return values

    pipeline.register("abs", replacement, overwrite=True)
    assert operation_doc("statistics", "fixture_range") == (fixture_range.__doc__, fixture_range)
    assert operation_doc("transforms", "abs") == (replacement.__doc__, replacement)


def test_axis_topics_follow_host_keys_and_leave_no_live_handles(monkeypatch):
    measures = DEFAULT_REGISTRY.measures
    monkeypatch.setitem(measures, "fixture_axis", lambda axis: axis.widths)
    snapshot = operation_topics("axes", DEFAULT_REGISTRY)
    assert "fixture_axis" in snapshot["measures"]
    snapshot["measures"].clear()
    assert "fixture_axis" in measures
    syntax = operation_topics("syntax", DEFAULT_REGISTRY)
    assert syntax["examples"]["v.mean@w.density"]["weight"] == "w.density"
    assert "available" not in syntax["examples"]["count.density"]
