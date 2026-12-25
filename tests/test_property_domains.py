"""Keep the public measurement namespace small and its actual owners independent."""

import importlib
import pickle
from graphlib import TopologicalSorter
from pathlib import Path

import pytest
from import_graph import runtime_importers

from pynbodyext import properties
from pynbodyext._routes import PROPERTIES


def test_curated_measurements_use_their_current_defining_modules():
    assert set(PROPERTIES) == set(properties.__all__)
    for name, path in PROPERTIES.items():
        obj = getattr(properties, name)
        assert obj.__module__ == path, name
        assert getattr(importlib.import_module(path), name) is obj
        assert pickle.loads(pickle.dumps(obj)) is obj


def test_property_package_contains_only_the_public_namespace():
    root = Path(properties.__file__).parent
    assert list(root.rglob("*.py")) == [root / "__init__.py"]
    assert not list(root.rglob("*.pyi"))


@pytest.mark.parametrize("path", ["generic", "matching", "catalogues.matching", "structure.inertia", "observing.ppv"])
def test_retired_property_imports_do_not_redirect(path):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"pynbodyext.properties.{path}")
    assert not hasattr(properties, path)


def test_analysis_and_products_do_not_require_concrete_calculator_modules():
    package = Path(properties.__file__).parents[1]
    modules = {}
    for area in ("analysis", "products"):
        graph = runtime_importers(package / area, package_root=package.parent)
        assert graph
        modules.update(graph)
    for owner, targets in modules.items():
        for target in targets:
            assert not target.startswith("pynbodyext.properties"), owner
            if target.startswith("pynbodyext.extensions."):
                assert target.startswith("pynbodyext.extensions._shared"), owner
    TopologicalSorter({owner: set(targets) & modules.keys() for owner, targets in modules.items()}).prepare()
