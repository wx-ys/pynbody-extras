"""Protect legacy module users and keep the new property domains independent."""

import ast
import importlib
import pickle
import subprocess
import sys
from graphlib import TopologicalSorter
from pathlib import Path

import pytest
from import_graph import runtime_importers

from pynbodyext import properties

DOMAINS = {
    "catalogues": "alignment clustering crossmatch environment matching membership neighbours population",
    "histories": "assembly events evolution track_environment trajectories windows",
    "structure": "bars binding dynamics inertia shape spin unbinding",
    "gas": "cgm directional equilibrium flows freefall jeans magnetism shocks species star_formation turbulence winds",
    "stellar": "abundance chemistry photometry",
    "observing": "absorption apertures columns kinematics lensing line_profiles observables observation ppv sightlines spectroscopy xray",
    "spatial": "clump_catalogue clumps grid_rays leaf_grid streamlines surfaces",
}
PREFIX = "pynbodyext.properties"


def test_domain_reload_preserves_registration_without_weakening_conflict_checks():
    code = """
import importlib
from pynbodyext.calculate.interfaces import registered_signature_type
from pynbodyext.calculate.nodes.post import Post

for path in ("bars", "gas.flows", "ppv"):
    module = importlib.reload(importlib.import_module("pynbodyext.properties." + path))
    for name in module.__all__:
        obj = getattr(module, name)
        if isinstance(obj, type) and issubclass(obj, Post):
            assert obj.available()[obj.name] is obj
        if isinstance(obj, type) and "signature_name" in vars(obj):
            assert registered_signature_type(obj.signature_name) is obj
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    ("group", "name"), [(group, name) for group, files in DOMAINS.items() for name in files.split()]
)
def test_legacy_property_imports_are_the_canonical_module(group, name):
    module = importlib.import_module(f"{PREFIX}.{group}.{name}")
    assert importlib.import_module(f"{PREFIX}.{name}") is getattr(properties, name) is module
    stub = Path(properties.__file__).with_name(name + ".pyi")
    exports = {
        alias.name
        for node in ast.parse(stub.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == f"{group}.{name}"
        for alias in node.names
        if alias.asname == alias.name
    }
    assert set(module.__all__) <= exports <= vars(module).keys()
    for key in module.__all__:
        obj = getattr(module, key)
        assert obj is getattr(properties, key)
        if obj.__module__.startswith(PREFIX + "."):
            assert obj.__module__ == f"{PREFIX}.{name}"
        reference = f"c{PREFIX}.{name}\n{key}\n.".encode("ascii")
        assert pickle.loads(reference) is obj


def test_domain_imports_are_acyclic_and_use_the_owner():
    root = Path(properties.__file__).parent
    graph = runtime_importers(root, package_root=root.parents[1])
    old = {f"{PREFIX}.{name}" for files in DOMAINS.values() for name in files.split()}
    dependencies = {group: set() for group in DOMAINS}
    for module, targets in graph.items():
        assert old.isdisjoint(targets), module
        owner = module.removeprefix(PREFIX + ".").partition(".")[0]
        if owner in dependencies:
            for target in targets:
                if target.startswith(PREFIX + "."):
                    group = target.split(".")[2]
                    if group in dependencies and group != owner:
                        dependencies[owner].add(group)
    TopologicalSorter(dependencies).prepare()


def test_historical_discovery_paths_and_domain_paths_have_the_same_owner():
    from pynbodyext import disclose

    for old, new in (
        ("api/pynbodyext.properties.matching", "api/pynbodyext.properties.catalogues.matching"),
        (
            "members/pynbodyext.properties.inertia.InertiaTensor",
            "members/pynbodyext.properties.structure.inertia.InertiaTensor",
        ),
        (
            "api/pynbodyext.properties.flows.RadialMassFlux.run",
            "api/pynbodyext.properties.gas.flows.RadialMassFlux.run",
        ),
        (
            "api/pynbodyext.calculate.bins._bars.bar_structure",
            "api/pynbodyext.calculate.bins._measurements._bars.bar_structure",
        ),
    ):
        assert disclose(old)["path"] == disclose(new)["path"]
