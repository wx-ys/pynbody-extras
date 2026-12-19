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


def test_explicit_recipe_names_retain_their_stored_keys():
    from pynbodyext.calculate import Bin1D, Pipeline
    from pynbodyext.properties import ParamSum
    from pynbodyext.transforms import ShiftPosTo, ShiftVelTo

    mass = ParamSum("mass")
    profile = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=20, mode="equaln")
    shifted = mass.transform(ShiftPosTo("com").then(ShiftVelTo("com")))
    # Captured on 0f48836, before moving the package.
    assert (
        Pipeline({"m": mass}).to_signature().hash == "75b3a68e38d2095a9f91ec44c6950c099933740265eb400265b3fbb351dbf7a9"
    )
    assert profile.to_signature().hash == "f93fd60e1d9d42fa5e0b4f96bcf35a4ae6ccd610e90fe578272dde67e6dc518b"
    assert shifted.to_signature().hash == "1c14506e136ee5acf6111d5869ab9778c8224dceb7434b217cfeb8d18832d09f"
