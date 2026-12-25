"""ADR-032. A fresh import must not traverse a removed package or an optional layer."""

import subprocess
import sys


def test_sublink_does_not_initialize_calculators_or_sql():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pynbodyext.sublink import SubLinkTree
assert not {"pynbodyext.calculate", "pynbodyext.database", "sqlalchemy", "pynbody"} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_calculate_is_the_implementation_package_and_does_not_load_sql():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from importlib.util import find_spec
from pynbodyext import StudyTable
from pynbodyext.calculate import PropertyBase, EvalEngine
from pynbodyext.calculate.runtime.engine import EvalEngine as Engine
from pynbodyext.calculate.store import InMemoryResultStore
assert EvalEngine is Engine
assert find_spec("pynbodyext.core") is None
assert not {"pynbodyext.database", "pynbodyext.orm", "pynbodyext.sql", "sqlalchemy", "psycopg"} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_current_recipe_names_reconstruct_without_the_removed_namespace():
    from pynbodyext.calculate import Bin1D, Pipeline
    from pynbodyext.properties import ParamSum
    from pynbodyext.transforms import ShiftPosTo, ShiftVelTo

    mass = ParamSum("mass")
    profile = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=20, mode="equaln")
    shifted = mass.transform(ShiftPosTo("com").then(ShiftVelTo("com")))
    from pynbodyext.calculate import CalculatorBase

    for node in (Pipeline({"m": mass}), profile, shifted):
        assert "pynbodyext.core." not in str(node.to_signature().payload)
        assert "pynbodyext.calculate." in str(node.to_signature().payload)
        assert CalculatorBase.from_key(node.signature_key).to_signature().hash == node.to_signature().hash
