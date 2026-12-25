"""Bin query providers are discovered independently of profile operations."""

import subprocess
import sys
from pathlib import Path


def test_new_bin_module_supplies_a_derived_field_and_a_typed_factory(tmp_path):
    (tmp_path / "sample_provider.py").write_text(
        """
from pynbodyext.calculate import derived, query_factory

@derived(name="provider_count", version=2, requires=("count",))
def scaled(columns, *, factor: int = 2):
    return factor * columns["count"]

@query_factory
def provider_scale(*, factor: int = 2):
    return scaled(factor=factor)
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import inspect
import sys
import pynbody
import pynbodyext.extensions.bin_derived as providers
from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.bins.science import ScienceQueries

assert not any(m.startswith("pynbodyext.extensions.bin_derived.") for m in sys.modules)
providers.__path__.append(sys.argv[1])
plan = Bin1D("x", edges=[-1, 1])
request = plan.queries.provider_scale(factor=3)
assert request.version == 2
assert ScienceQueries.provider_scale(factor=3) == request
assert inspect.getattr_static(ScienceQueries, "provider_scale").__func__ is plan.queries.provider_scale
assert "provider_scale" in dir(ScienceQueries)
sim = pynbody.new(star=2)
grid = plan(sim)
assert "provider_scale" in dir(grid.queries)
assert request == grid.queries.provider_scale(factor=3)
assert grid[request].tolist() == [6]
assert CalculatorBase.from_key(plan[request].signature_key)(sim).tolist() == [6]
assert "pynbodyext.extensions.profile_posts.stellar" not in sys.modules
from pathlib import Path
from scripts.refresh_query_types import TARGET, refresh
copy = Path(sys.argv[1]) / "_preview.py"
copy.write_bytes(TARGET.read_bytes())
assert not refresh(copy, check=True)
assert copy.read_bytes() == TARGET.read_bytes()
assert refresh(copy, check=False)
assert "provider_scale = staticmethod(_sample_provider.provider_scale)" in copy.read_text(encoding="utf-8")
assert refresh(copy, check=True)
""",
            str(tmp_path),
        ],
        check=True,
    )


def test_query_factories_protect_view_methods_and_other_providers():
    import pytest

    from pynbodyext.calculate import Bin1D, query_factory

    original = Bin1D("r").queries.jeans

    def jeans():
        pass

    def describe():
        pass

    def group():
        pass

    def mro():
        pass

    for function in (jeans, describe, group, mro):
        with pytest.raises(ValueError, match=function.__name__):
            query_factory(function)
    assert Bin1D("r").queries.jeans is original

    def misplaced():
        pass

    misplaced.__module__ = "pynbodyext.extensions.profile_posts.example"
    with pytest.raises(ValueError, match="bin_derived"):
        query_factory(misplaced)


def test_type_checking_shortcuts_match_the_discovered_factories():
    script = Path(__file__).resolve().parents[1] / "scripts" / "refresh_query_types.py"
    subprocess.run([sys.executable, "-I", "-X", "utf8", str(script), "--check"], check=True)


def test_factory_inventory_handles_user_annotations():
    from scripts.audit_registries import _return_type

    def typed() -> int:
        return 1

    def untyped():
        return 1

    assert _return_type(typed) == "int"
    assert _return_type(untyped) == "Any"


def test_existing_factory_qualifications_and_runtime_types_are_preserved():
    import inspect
    from typing import get_type_hints

    from pynbodyext.calculate import Bin1D
    from pynbodyext.calculate.bins import science

    factories = dict(inspect.getmembers(science.ScienceQueries, inspect.isfunction))
    queries = Bin1D("rxy").queries
    from pynbodyext.extensions.bin_derived import radial

    assert not hasattr(science, "fourier")
    assert factories["fourier"] is radial.fourier is queries.fourier
    assert get_type_hints(queries.fourier)["return"] is type(queries.fourier())
    assert set("fourier rotation_curve spin abundance jeans free_fall deposit extrema".split()) <= factories.keys()


def test_manual_registration_cannot_hide_a_factory_before_the_first_lookup():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import inspect
from pynbodyext.calculate import Bin1D, query_factory
from pynbodyext.calculate.bins.science import ScienceQueries
def jeans():
    pass
try:
    query_factory(jeans)
except ValueError as exc:
    assert "jeans" in str(exc)
else:
    raise AssertionError("A manual registration hid the built-in factory")
assert Bin1D("r").queries.jeans is not jeans
@query_factory
def late_example():
    return "count"
assert inspect.getattr_static(ScienceQueries, "late_example").__func__ is late_example
assert query_factory(late_example) is late_example
""",
        ],
        check=True,
    )


def test_particle_scientific_columns_are_discovered_without_changing_string_recipes():
    from pynbodyext.calculate.bins.builtins import basic
    from pynbodyext.extensions.bin_derived import particle_fields
    from pynbodyext.calculate.bins.extensions import encode_key
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY

    for name, original in (("vcirc", "_vcirc"), ("gas_fraction", "gas_fraction")):
        field = DEFAULT_REGISTRY.definition(name)
        assert field.func.__module__.startswith("pynbodyext.extensions.bin_derived.")
        assert field.func is getattr(particle_fields, original)
        assert not hasattr(basic, original)
        assert field.version == 0
        assert encode_key(name) == name
