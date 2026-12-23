"""Exercise public recipe and persistence examples without database connections."""

import doctest
import importlib
import inspect

import pytest

CALCULATE = """
CalculatorBase CombinedCalculator Param dataclass_calc FilterBase BoundPost Post RuntimeCalculatorBase
TransformBase TransformChain TransformPlan TransformStep ParamSpec ParamView collect_param_specs
DynamicParamSpec SampleTable
RecordRef ResultRecord ResultStore compute_calculator_key CatalogEntry SignatureCatalog ValueCodec
""".split()
STORE = """
SignatureMismatchError UnstableSignatureError UnstableSimIdentityError ExternalFileInspection ExternalFileRef
""".split()
MODELS = """
Base Catalogue CatalogueObject DataLocation DataObject Recipe ResultLink Run Selection Simulation Timestep
""".split()


@pytest.mark.parametrize(
    "path",
    [f"calculate.{name}" for name in CALCULATE]
    + [f"calculate.params.{name}" for name in ("RuntimeValueResolver", "StandaloneValueResolver", "ValueResolver")]
    + [f"calculate.store.{name}" for name in STORE]
    + [f"orm.{name}" for name in MODELS]
    + ["StudyTable"],
)
def test_recipe_example(path, tmp_path):
    package, _, name = f"pynbodyext.{path}".rpartition(".")
    obj = getattr(importlib.import_module(package), name)
    doc = inspect.cleandoc(obj.__doc__ or "")
    assert "Examples\n--------\n" in doc
    prompts = doc.split("Examples\n--------\n", 1)[1]
    assert ">>> assert " in prompts
    env = {"folder": tmp_path}
    if name == "StudyTable":
        from pynbodyext import StudyTable
        from pynbodyext.calculate.store.identity import sim_identity_key
        from pynbodyext.calculate.study.definition import ObjectRef, StudyDefinition
        from pynbodyext.calculate.study.table import StudyCell
        from pynbodyext.properties import ParamSum

        uid = "00000000-0000-0000-0000-000000000001"
        identity = ("sim", "demo")
        root = ObjectRef(uid, identity, ("input", sim_identity_key(identity)), "box")
        columns = (("mass", ParamSum("mass").to_signature().to_json(full=True)),)
        definition = StudyDefinition(uid, (root,), columns)
        cells = {(root.key, "mass"): StudyCell("not_run")}
        table = StudyTable(definition, "run", 1.0, 2.0, "manual", "raise", None, (root.key,), cells)
        env["path"] = tmp_path / "study.json"
        table.save(env["path"])
    example = doctest.DocTestParser().get_doctest(prompts, env, path, inspect.getfile(obj), 0)
    result = doctest.DocTestRunner().run(example)
    assert result.failed == 0 and result.attempted == len(example.examples)
