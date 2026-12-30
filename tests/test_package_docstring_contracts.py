"""Keep scientific methods, recorded data and presentation helpers independently discoverable."""

import csv
import doctest
import importlib
import inspect
from pathlib import Path

import pytest

from pynbodyext import disclose

INVENTORY = Path("docs/agent/inventory.csv")


def test_every_measurement_index_name_leads_to_an_example_and_a_contract():
    from pynbodyext import properties

    for name in properties.__all__:
        entry = disclose("pynbodyext.properties." + name)
        sections = set(entry["sections"])
        assert {"Examples", "See Also"} <= sections, name
        assert sections.intersection({"Attributes", "Returns", "Yields"}), name
        if entry["role"] in {"measurement", "function", "postprocessor"}:
            assert "Notes" in sections, name


def test_public_exports_explain_their_contract_beyond_the_summary():
    with INVENTORY.open(encoding="utf-8", newline="") as stream:
        gaps = [
            r["definition"]
            for r in csv.DictReader(stream)
            if r["visibility"] == "export" and r["documentation"] in ("missing", "one-line")
        ]
    assert not gaps, gaps


def test_every_exported_class_and_function_includes_a_worked_example():
    with INVENTORY.open(encoding="utf-8", newline="") as stream:
        exports = [
            row
            for row in csv.DictReader(stream)
            if row["visibility"] == "export" and row["role"] not in {"module", "value", "type-alias"}
        ]
    assert exports
    for row in exports:
        target = "api/" + row["definition"]
        api = disclose(target)
        assert api["summary"].endswith("."), target
        if "Attributes" in api["sections"]:
            attributes = disclose(target, section="Attributes", max_chars=16000)["content"]
            assert "None|" not in attributes, target
        assert "Examples" in api["sections"], target
        assert ">>>" in disclose(target, section="Examples")["content"], target


@pytest.mark.parametrize("area", ["diagnostics", "runtime", "display", "result"])
def test_runtime_records_describe_their_fields(area):
    with INVENTORY.open(encoding="utf-8", newline="") as stream:
        records = [
            r
            for r in csv.DictReader(stream)
            if r["definition"].startswith("pynbodyext.calculate." + area + ".")
            and r["visibility"] == "export"
            and r["attributes"]
            and r["role"] == "record"
        ]
    assert records
    for row in records:
        reference = disclose(row["definition"])
        if "Attributes" in reference["sections"]:
            content = disclose(row["definition"], section="Attributes")["content"]
            for name in row["attributes"].split():
                assert name in content, (row["definition"], name)
        else:
            assert "Parameters" in reference["sections"] or "Description" in reference["sections"], row["definition"]


EXAMPLES = {
    "calculate.result.enums": "normalize_kind normalize_error_policy normalize_revert_policy",
    "calculate.nodes.expr": "ConstantProperty LambdaProperty OpProperty",
    "calculate.nodes.filters": "AndFilter OrFilter NotFilter",
    "calculate.nodes.transforms": "chain_transforms",
    "calculate.params.resolution": "dynamic_value_signature dynamic_value_dependencies",
    "calculate.runtime.progress": "resolve_progress_sink",
    "calculate.runtime.runtime": "current_runtime",
    "calculate.store.base": "InMemoryResultStore",
    "calculate.store.codec": "external_outputs",
    "calculate.store.measurements": "Measurement",
    "calculate.sample": "SampleRow",
    "calculate.result.signature": "calculator_to_signature",
    "calculate.interfaces": "is_calculator_node",
    "calculate.bins.nodes": "FieldJob",
    "calculate.bins._query_engines": "DensityResolver StatPipeline",
    "calculate.bins._query_cache": "ApplyKey DerivedKey PipelineStatKey QueryCache",
    "calculate.bins.plot": "BinPlotMixin",
    "calculate.bins.query": "BinQueryService",
    "calculate.bins.result": "BinsResultEngine",
    "calculate.bins.sph_render": "SphRender",
    "calculate.bins._adapters.sph": "BinSphRenderMixin",
    "gravity": "Gravity",
    "kernels.grids": "grid_slices real_fft_wavenumbers sample_grid",
    "util.deps": "require_native_symbol",
    "_disclosure": "disclose",
    "util.arrays": "match_ids",
    "calculate.display": "compact_repr html_escape format_time format_mem repr_styles hidden_summary set_repr_style",
}


@pytest.mark.parametrize("module,name", [(m, n) for m, names in EXAMPLES.items() for n in names.split()])
def test_framework_standalone_examples(module, name, monkeypatch):
    if module == "gravity":
        from native_helpers import require_native

        require_native()
    if name == "set_repr_style":
        from pynbodyext.calculate import display

        monkeypatch.setattr(display, "_GLOBAL_STYLE", display._GLOBAL_STYLE.copy())
    namespace = importlib.import_module("pynbodyext." + module)
    obj = getattr(namespace, name)
    doc = inspect.cleandoc(obj.__doc__ or "")
    body = doc.partition("Examples\n--------")[2]
    test = doctest.DocTestParser().get_doctest(body, {}, name, namespace.__file__, 0)
    result = doctest.DocTestRunner().run(test)
    assert 0 < result.attempted == len(test.examples) and not result.failed, name
