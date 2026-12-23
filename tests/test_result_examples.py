"""Run examples of signature, execution record and solver configuration APIs."""

import doctest
import inspect
from importlib import import_module

import pynbody
import pytest
from pynbody.array import SimArray

ENTRIES = {
    "pynbodyext.calculate.interfaces": (
        "CalculatorNode",
        "ScopeLike",
        "decode_calculator_payload",
        "encode_calculator_payload",
        "is_stable_sim_identity",
        "make_node",
        "register_calculator_layer",
        "register_node_factory",
        "register_signature_type",
        "resolve_signature_type",
        "signature_type_name",
        "signature_type_version",
    ),
    "pynbodyext.calculate.result.enums": (
        "BuiltinKinds",
        "CachePolicy",
        "EffectPolicy",
        "ErrorPolicy",
        "NodeStatus",
        "RecordPolicy",
        "RevertPolicy",
    ),
    "pynbodyext.calculate.result.exceptions": ("CalculatorError", "CycleError"),
    "pynbodyext.calculate.result.query": ("ResultQuery",),
    "pynbodyext.calculate.result.reports": ("cache_section",),
    "pynbodyext.calculate.result.repr": ("ResultRepr",),
    "pynbodyext.calculate.result.result": ("ErrorInfo", "ProvenanceInfo", "Result", "ResultNode", "ValueSummary"),
    "pynbodyext.calculate.result.signature": (
        "CalculatorSignature",
        "calculator_from_signature",
        "calculator_pack",
        "calculator_parameter_rows",
        "calculator_pretty_init_args",
        "calculator_unpack",
    ),
    "pynbodyext.gravity.base": ("KernelKind",),
}


@pytest.mark.parametrize(
    ("module", "name"), [pytest.param(module, name, id=name) for module, names in ENTRIES.items() for name in names]
)
def test_result_examples(module, name):
    obj = getattr(import_module(module), name)
    doc = inspect.cleandoc(obj.__doc__ or "")
    _, marker, examples = doc.partition("\nExamples\n--------\n")
    assert marker
    assert "from pynbodyext" in examples
    sim = pynbody.new(star=2)
    sim["mass"] = SimArray([1.0, 3.0], "Msol")
    test = doctest.DocTestParser().get_doctest(examples, {"sim": sim}, name, inspect.getfile(obj), 0)
    assert any(case.want or "assert" in case.source for case in test.examples)
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0 and result.attempted == len(test.examples)
