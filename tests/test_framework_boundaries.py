"""Exercise lazy imports in new interpreters without process-wide registration state."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("statement", "blocked"),
    [
        ("from pynbodyext.calculate.store.measurements import Measurement", ("calculate.runtime.engine",)),
        ("from pynbodyext.calculate import CalculatorSignature", ("calculate.nodes.pipeline",)),
        ("from pynbodyext import StudyTable", ("calculate.runtime.engine",)),
        (
            "from pynbodyext.viz import Camera",
            ("extensions.properties.voronoi", "calculate.bins.nodes", "extensions.postprocessors.products"),
        ),
        ("from pynbodyext import Database", ("filters.filt", "calculate.bins.volumes", "calculate.bins.archive")),
    ],
)
def test_public_import_skips_unrelated_implementations(statement, blocked):
    code = f"""
import sys
class Blocked:
    def find_spec(self, name, *args):
        if name in {tuple("pynbodyext." + module for module in blocked)!r}:
            raise ImportError('unrelated dependency ' + name)
sys.meta_path.insert(0, Blocked())
{statement}
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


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


def test_builtin_calculators_have_signature_routes():
    from pynbodyext._routes import SIGNATURES

    for key in ("Bin1D", "BinND", "Pipeline", "TransformPlan", "TransformChain", "LambdaProperty"):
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


def test_measurement_index_uses_routes_and_preserves_localized_prose():
    from scripts.refresh_routes import measurement_index

    routes = {"Mass": "pynbodyext.extensions.properties.base", "Mean": "pynbodyext.extensions.properties.base"}
    header = "# Topic\n\n"
    row = "| `base` | [name](../extensions/properties/base.py) | Local description | "
    for suffix, separator in [("README.md", ", "), ("README.zh-CN.md", "、")]:
        rendered = measurement_index(header + row + "`Removed` |\n", routes, suffix)
        assert rendered == header + row + "`Mass`" + separator + "`Mean` |\n"
        assert measurement_index(rendered, routes, suffix) == rendered
        with pytest.raises(ValueError, match="owner"):
            measurement_index(header, routes, suffix)
        with pytest.raises(ValueError, match="duplicate"):
            measurement_index(rendered + rendered, routes, suffix)


def test_duplicate_facade_names_fail_before_routes_are_written(tmp_path, monkeypatch):
    from scripts import refresh_routes

    package = tmp_path / "pynbodyext"
    (package / "properties").mkdir(parents=True)
    monkeypatch.setattr(refresh_routes, "ROOT", tmp_path)
    monkeypatch.setattr(refresh_routes, "PACKAGE", package)
    (package / "properties/__init__.py").write_text(
        "if TYPE_CHECKING:\n    from .first import Mass\n    from .second import Mass\n"
    )
    with pytest.raises(ValueError, match="Duplicate.*Mass"):
        refresh_routes._facade("properties")
