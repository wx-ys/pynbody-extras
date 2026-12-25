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
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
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


def test_removed_module_shortcuts_do_not_reappear():
    from pynbodyext import log
    from pynbodyext.calculate import CalculatorBase
    from pynbodyext.calculate.bins import statistics

    assert not hasattr(CalculatorBase, "signature_aliases")
    assert not {"evaluate_statistic", "is_statistic_name"} & vars(statistics).keys()
    assert not {"ufstring", "cfstring"} & vars(log).keys()
