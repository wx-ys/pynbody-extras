"""Portable methods, order-sensitive constants and failed family activation."""

import json

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_extension_discovery import run_probe

from pynbodyext.calculate import Bin1D, CalculatorBase, ConstantProperty, InMemoryResultStore, Pipeline, PropertyBase
from pynbodyext.calculate.nodes.expr import OpProperty
from pynbodyext.calculate.result.exceptions import CycleError
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum


@pytest.mark.parametrize("reverse", [False, True])
def test_arithmetic_keeps_numeric_types_and_comparison_direction(reverse):
    sim = pynbody.new(star=2)
    sim["n"] = SimArray([2_000_000_000, 2_000_000_000], "1")
    sim["small"] = SimArray([0.5, 0.5], "pc")
    sim["large"] = SimArray([0.0005, 0.0005], "kpc")
    n, left, right = map(ParamSum, ("n", "small", "large"))
    calculations = {
        "integer": n ** 2, "real": n ** 2.0, "ab": left.eq_(right), "ba": right.eq_(left),
        "ne_ab": OpProperty("ne", [left, right]), "ne_ba": OpProperty("ne", [right, left]),
    }
    if reverse:
        calculations = dict(reversed(calculations.items()))
    expected = {k: v(sim) for k, v in calculations.items()}
    assert expected["real"] == 1.6e19
    for a, b in (("integer", "real"), ("ab", "ba"), ("ne_ab", "ne_ba")):
        assert calculations[a].signature_key != calculations[b].signature_key
    plan = Pipeline(calculations)
    for current in (plan, CalculatorBase.from_key(plan.signature_key)):
        result = current(sim)
        assert result == expected
        assert np.asarray(result["real"]).dtype.kind == "f"
    store = InMemoryResultStore()
    for calc in calculations.values():
        assert not calc.run(sim, store=store).from_store
        assert calc.run(sim, store=store).from_store


def test_builtin_numbers_retain_their_scalar_type_on_reconstruction():
    for number in (2, 2.0):
        calc = ConstantProperty(number)
        assert calc.to_signature().payload["number_type"] == type(number).__name__
        restored = CalculatorBase.from_key(calc.signature_key)
        assert type(restored(pynbody.new(1))) is type(number)


def test_interrupted_query_publication_restores_the_factory_namespace():
    run_probe("""
from pynbodyext import _assembly as assembly
from pynbodyext.calculate.bins.science import ScienceQueries, _FACTORIES, query_factories
before = dict(vars(ScienceQueries))
factories = _FACTORIES.copy()
commit = assembly._publish
def interrupt(group, pending):
    if group == "bin_derived":
        raise KeyboardInterrupt()
    commit(group, pending)
assembly._publish = interrupt
try:
    query_factories()
except KeyboardInterrupt:
    pass
else:
    raise AssertionError("provider did not interrupt")
assert vars(ScienceQueries) == before
assert _FACTORIES == factories
try:
    query_factories()
except RuntimeError:
    pass
else:
    raise AssertionError("incomplete publication was exposed")
""")


def test_extended_values_keep_adjacent_numbers_across_print_settings_and_processes():
    x = np.longdouble(1)
    y = np.nextafter(x, np.longdouble(2))
    expected = [Sphere(r).signature_key for r in (x, y)]
    with np.printoptions(precision=1, legacy="1.13"):
        actual = [Sphere(r).signature_key for r in (x, y)]
    assert actual == expected and actual[0] != actual[1]
    run_probe("""
import json, sys, numpy as np
from pynbodyext.calculate import CalculatorBase
from pynbodyext.filters import Sphere
a, b = [CalculatorBase.from_key(key) for key in json.loads(sys.stdin.read())]
assert a.radius == 1 and b.radius == np.nextafter(np.longdouble(1), np.longdouble(2))
""", stdin=json.dumps(actual))


def test_special_subclasses_cannot_replay_as_their_parent():
    class Double(OpProperty):
        signature_name = "tests.stage3.double"
        signature_version = 4

        def execute(self, ctx, input):
            return 2 * super().execute(ctx, input)

    inputs = [ConstantProperty(2), ConstantProperty(3)]
    a, b = OpProperty("add", inputs), Double("add", inputs)
    assert a.signature() != b.signature()
    assert b.to_signature().payload["version"] == 4
    for graph in ({"a": a, "b": b}, {"b": b, "a": a}):
        assert Pipeline(graph)(pynbody.new(1)) == {"a": 5, "b": 10}
    with pytest.raises(ValueError, match="portable"):
        _ = b.signature_key


def test_cyclic_signature_raises_a_controlled_error():
    class Recursive(PropertyBase):
        def declared_dependencies(self):
            return [self]

        def calculate(self, sim, params=None):
            return 1

    with pytest.raises(CycleError):
        Recursive().to_signature()


def test_grid_fields_with_equal_values_cannot_exchange_axis_geometry():
    sim = pynbody.new(star=2)
    sim["pos"].units = "kpc"
    sim["x"][:] = [0.5, 1.5]
    sim["mass"] = SimArray([2, 5], "Msol")
    a, b = (ConstantProperty(Bin1D("x", edges=[0, 1, end])(sim)["mass.sum"]) for end in (2, 3))
    assert a.signature() != b.signature()
    assert not a.to_signature().stable and not a.to_signature().constructible
    out = Pipeline({"a": a, "b": b})(sim)
    assert out["a"].bins is not out["b"].bins
    with pytest.raises(ValueError, match="portable"):
        _ = a.signature_key


@pytest.mark.parametrize("kind", ["arithmetic_version", "branch_scope_version", "bin_query_version"])
def test_missing_or_unknown_method_versions_cannot_change_silently(kind):
    m = ParamSum("mass")
    calc = {
        "arithmetic_version": m.clip(vmin=1),
        "branch_scope_version": Pipeline({"m": m}),
        "bin_query_version": Bin1D("x", edges=[0, 1]).with_active(["count"]),
    }[kind]
    data = json.loads(calc.to_signature().to_json())
    data["payload"].pop(kind)
    with pytest.warns(UserWarning, match=kind):
        CalculatorBase.from_signature(data)
    for invalid in (999, True):
        data["payload"][kind] = invalid
        with pytest.raises(ValueError, match=kind):
            CalculatorBase.from_signature(data)


@pytest.mark.parametrize("fault", ["interrupt", "empty"])
def test_incomplete_family_never_becomes_ready(fault):
    run_probe("""
import sys
from pynbodyext import _assembly as a
from pynbodyext.calculate import ImagePost, ProfilePost
from pynbodyext.calculate.nodes.post import _OPERATIONS
real, listing = a.import_module, a.pkgutil.iter_modules
def load(name):
    if name.endswith(".image_posts.photometry"):
        raise KeyboardInterrupt()
    return real(name)
if sys.argv[1] == "interrupt":
    a.import_module = load
else:
    a.pkgutil.iter_modules = lambda paths: iter(())
try:
    ImagePost.available()
except KeyboardInterrupt:
    assert sys.argv[1] == "interrupt"
except RuntimeError as exc:
    assert sys.argv[1] == "empty" and "image_posts" in str(exc)
else:
    raise AssertionError("accepted partial registration")
finally:
    a.import_module, a.pkgutil.iter_modules = real, listing
try:
    ImagePost.available()
except RuntimeError as exc:
    assert "image_posts" in str(exc)
else:
    raise AssertionError("accepted incomplete retry")
assert not any(k.startswith("image.") for k in _OPERATIONS)
assert ProfilePost.available()
""", fault)


def test_field_mapping_order_and_ordinary_reuse():
    @PropertyBase.dataclass
    class First(PropertyBase):
        fields: dict

        def calculate(self, sim, params=None):
            return next(iter(self.fields.values()))

    left, right = First({"m": 10, "x": 7}), First({"x": 7, "m": 10})
    assert left.signature() != right.signature()
    result = Pipeline({"a": left, "b": right, "c": left}).run(pynbody.new(1))
    assert result.value == {"a": 10, "b": 7, "c": 10}
    assert result.named["a"] is result.named["c"]


def test_registration_interrupt_rolls_back_provider_types_and_earlier_tables(tmp_path):
    (tmp_path / "zz_interrupted.py").write_text("""
from pynbodyext.calculate.interfaces import register_signature_type

class Incomplete:
    signature_name = "tests.interrupted.measurement"

register_signature_type(Incomplete)
raise KeyboardInterrupt()
""", encoding="utf8")
    run_probe("""
import sys
from pynbodyext.calculate import ImagePost
from pynbodyext.calculate.interfaces import registered_signature_type
import pynbodyext.extensions.image_posts as folder
folder.__path__.append(sys.argv[1])
try:
    ImagePost.available()
except KeyboardInterrupt:
    pass
else:
    raise AssertionError("provider did not interrupt")
assert registered_signature_type("tests.interrupted.measurement") is None
""", str(tmp_path))
