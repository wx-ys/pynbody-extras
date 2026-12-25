"""Exercise lazy imports in new interpreters without process-wide registration state."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("statement", "blocked"),
    [
        ("from pynbodyext.calculate.store.measurements import Measurement", "calculate.runtime.engine"),
        ("from pynbodyext.calculate import CalculatorSignature", "calculate.nodes.pipeline"),
        ("from pynbodyext import StudyTable", "calculate.runtime.engine"),
        ("from pynbodyext.viz import Camera", "extensions.properties.voronoi"),
        ("from pynbodyext.viz import Camera", "calculate.bins.nodes"),
        ("from pynbodyext.viz import Camera", "extensions.postprocessors.products"),
        ("from pynbodyext import Database", "filters.filt"),
        ("from pynbodyext import Database", "calculate.bins.volumes"),
        ("from pynbodyext import Database", "calculate.bins.archive"),
    ],
)
def test_public_import_skips_unrelated_implementations(statement, blocked):
    code = f"""
import sys
class Blocked:
    def find_spec(self, name, *args):
        if name == 'pynbodyext.{blocked}':
            raise ImportError('unrelated dependency ' + name)
sys.meta_path.insert(0, Blocked())
{statement}
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_former_forwarders_are_absent():
    from importlib.util import find_spec

    for path in (
        "properties.flows",
        "properties.base",
        "calculate.bins._bars",
        "calculate.bins.deposition",
        "viz._recording",
    ):
        assert find_spec("pynbodyext." + path) is None, path


def test_each_lazy_route_targets_an_importable_public_symbol():
    from importlib import import_module

    from pynbodyext import _routes

    for package, routes in (
        ("calculate", _routes.CALCULATE),
        ("calculate.bins", _routes.BINS),
        ("calculate.runtime", _routes.RUNTIME),
        ("calculate.store", _routes.STORE),
        ("properties", _routes.PROPERTIES),
        ("viz", _routes.VIZ),
    ):
        public = import_module("pynbodyext." + package)
        assert set(public.__all__) <= routes.keys()
        for name, path in routes.items():
            owner = import_module(path)
            item = getattr(owner, name, owner)
            assert getattr(public, name) is item, (package, name, path)


def test_runtime_registry_excludes_retired_names():
    from pynbodyext._routes import RECORDS, SIGNATURES
    from pynbodyext.calculate.interfaces import registered_signature_type

    assert all(not name.startswith("pynbodyext.core.") for name in SIGNATURES)
    assert not any(name.startswith("pynbodyext.properties.") for name in RECORDS)
    for key in ("Bin1D", "BinND", "Pipeline", "TransformPlan", "TransformChain", "LambdaProperty"):
        assert registered_signature_type(f"pynbodyext.core.calculate.{key}") is None
        assert f"pynbodyext.calculate.{key}" in SIGNATURES


def test_structural_adapter_routes_load_only_the_declared_package_modules():
    code = """
import sys
from pynbodyext import _assembly
from pynbodyext._routes import ADAPTERS
assert not _assembly.ensure_adapter("value.os.system")
assert "pynbodyext.calculate" not in sys.modules
prefix = "pynbodyext.calculate.bins."
for key, owner in ADAPTERS.items():
    assert owner.isidentifier()
    operation = _assembly.resolve_post(key)
    assert operation.__module__ == prefix + owner and operation.operation_id == key
assert not any(name.startswith("pynbodyext.extensions.") for name in sys.modules)
from pynbodyext.calculate import Post
assert ADAPTERS == {
    op.operation_id: op.__module__.removeprefix(prefix)
    for op in Post.for_family("value").values() if op.__module__.startswith(prefix)
}
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_generated_adapter_owners_use_package_declarations_without_importing(tmp_path, monkeypatch):
    from scripts import refresh_routes

    package = tmp_path / "pynbodyext"
    bins = package / "calculate" / "bins"
    bins.mkdir(parents=True)
    monkeypatch.setattr(refresh_routes, "ROOT", tmp_path)
    monkeypatch.setattr(refresh_routes, "PACKAGE", package)
    declaration = """
from pynbodyext.calculate.nodes.post import Post as Value
from abc import abstractmethod
class Abstract(Value[object, int]):
    @abstractmethod
    def process(self, value):
        pass
class Demo(Value[object, int], name="sample"):
    def process(self, value):
        return 0
raise AssertionError("Route generation cannot import implementation modules")
"""
    (bins / "example.py").write_text(declaration, encoding="utf-8")
    (bins / "foreign.py").write_text(declaration.replace("pynbodyext.calculate.nodes.post", "other"), encoding="utf-8")
    (package / "outside.py").write_text(declaration, encoding="utf-8")
    assert refresh_routes._owners()[2] == {"value.sample": "example"}
    other = bins / "other.py"
    other.write_text(declaration, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate.*value.sample"):
        refresh_routes._owners()
    other.write_text(declaration.replace('"sample"', "settings.name"), encoding="utf-8")
    with pytest.raises(ValueError, match="literal"):
        refresh_routes._owners()


def test_removed_module_shortcuts_do_not_reappear():
    from pynbodyext import log
    from pynbodyext.calculate import CalculatorBase
    from pynbodyext.calculate.bins import statistics

    assert not hasattr(CalculatorBase, "signature_aliases")
    assert not {"evaluate_statistic", "is_statistic_name"} & vars(statistics).keys()
    assert not {"ufstring", "cfstring"} & vars(log).keys()
