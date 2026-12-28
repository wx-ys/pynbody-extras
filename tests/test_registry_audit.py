"""Check the built-in registry inventory against public discovery and recipe behavior."""

import doctest
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pynbodyext.calculate import Bin1D, ImagePost, ProfilePost, VolumePost


@pytest.fixture(scope="module")
def inventory():
    return json.loads(Path("docs/agent/registries.json").read_text(encoding="utf-8"))


def test_builtin_audit_is_reproducible_in_a_clean_interpreter():
    command = [sys.executable, "scripts/audit_registries.py", "--check"]
    check = subprocess.run(command, capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stdout + check.stderr


def test_registered_columns_distinguish_visibility_from_geometry(inventory):
    columns = inventory["derived"]
    assert inventory["counts"]["hidden"] == sum(c["hidden"] for c in columns.values())
    assert inventory["counts"]["listed"] == len(columns) - inventory["counts"]["hidden"]
    rings = Bin1D("rxy", nbins=1).queries
    for name in ("A2", "pattern_speed2", "density", "toomre_q_star", "los_velocity"):
        info = rings.describe(name)
        assert columns[name]["hidden"] is False
        assert "available" not in columns[name]
        for key in ("version", "axis", "ndim", "coordinates", "requires", "particles", "allow_sph", "defaults"):
            assert columns[name][key] == json.loads(json.dumps(info[key]))
    assert columns["gas_fraction"]["has_condition"]
    assert "vel" not in columns["A2"]["particles"]
    assert "vel" in columns["pattern_speed2"]["particles"]
    assert not Bin1D("x", nbins=1, alias="rxy").queries.describe("A2")["available"]
    assert inventory["query_factories"]["fourier"]["defaults"]["m"] == 2
    hidden = rings.fourier(m=7).amplitude.name
    assert columns[hidden]["hidden"] and hidden not in rings.names()


def test_axes_and_factory_settings_distinguish_optional_from_required(inventory):
    assert {"lin", "equaln"} <= set(inventory["axes"]["algorithms"])
    assert "annulus" in inventory["axes"]["measure_types"]
    assert "center" in inventory["axes"]["properties"]
    factories = inventory["query_factories"]
    assert factories["abundance"]["required_parameters"] == ["numerator", "denominator"]
    assert "m" in factories["fourier"]["keyword_only"]
    assert factories["photometry"]["variadic"] == ["fields"]


def test_image_view_receivers_are_distinct_from_post_operations(inventory):
    from pynbodyext.imaging.image import ImageData

    views = inventory["image_views"]
    assert set(views) <= ImageData.views().keys()
    assert "smooth" in views["process"]["properties"]
    assert "imshow" in views["display"]["methods"]
    assert views["post"]["operations"]["smooth"] == "image.smooth"
    assert set(views["post"]["operations"].values()) <= inventory["posts"].keys()


def test_statistic_matchers_are_not_a_finite_list_of_query_strings(inventory):
    stats = inventory["statistics"]
    assert stats["min"]["weighted"] is False
    assert stats["median"]["canonical"] == "p50"
    assert "med" in stats["median"]["aliases"]
    assert stats["p16"]["method"] == "legacy"
    assert stats["icdf50"]["method"] == "inverted_cdf"
    assert inventory["transforms"]["abs"]["version"] == 0
    queries = Bin1D("x", nbins=1).queries
    examples = inventory["syntax"]["examples"]
    for key in ("v.abs.icdf84.5@mass", "v.mean@w.density", "count.density"):
        info = queries.describe(key)
        del info["available"]
        assert examples[key] == json.loads(json.dumps(info))


def test_post_identity_keeps_both_smooth_operations_and_settings_dependent_columns(inventory):
    posts = inventory["posts"]
    for family, name in ((ImagePost, "smooth"), (VolumePost, "smooth"), (ProfilePost, "bar")):
        op = family.available()[name]
        assert posts[op.operation_id]["version"] == op.version
    assert posts["image.smooth"]["implementation"] != posts["volume.smooth"]["implementation"]
    assert "requires" not in posts["image.smooth"]
    assert posts["value.conditional"]["requires"] is None
    assert posts["profile.fit"]["requires"] == []
    bar = ProfilePost.available()["bar"]
    assert posts["profile.bar"]["requires"] == list(bar().requires)
    assert posts["profile.bar"]["conditional_requires"] == {"pattern_speed": ["pattern_speed2"]}
    assert "pattern_speed_requires" not in posts["profile.bar"]
    assert posts["profile.bar"]["requires"] + posts["profile.bar"]["conditional_requires"]["pattern_speed"] == list(
        bar(pattern_speed=True).requires
    )


def test_host_snapshots_are_read_only_and_independent_of_late_registrations():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
from pynbodyext.calculate import Bin1D, derived, query_factory
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
from pynbodyext.calculate.bins.science import query_factories
factories = query_factories()
definitions = DEFAULT_REGISTRY.derived_definitions()
assert factories["fourier"] is Bin1D("rxy", nbins=1).queries.fourier
assert definitions["fourier_amplitude"].hidden
assert definitions["count"] is DEFAULT_REGISTRY.definition("count")
assert not any(m.startswith("pynbodyext.extensions.profile_posts.") for m in sys.modules)
for table in (factories, definitions):
    try:
        table["missing"] = None
    except TypeError:
        pass
    else:
        raise AssertionError("Snapshot should be immutable")
@derived(name="late_column", version=1, requires=("count",))
def late(columns):
    return columns["count"]
@query_factory
def late_example():
    return late()
assert "late_column" not in definitions and "late_example" not in factories
assert "late_column" in DEFAULT_REGISTRY.derived_definitions()
assert query_factories()["late_example"] is late_example
@query_factory
@derived(name="one_column", version=1, requires=("count",))
def direct_example(columns, *, lower=0):
    return columns["count"] >= lower
from scripts.audit_registries import inventory
metadata = inventory()
assert metadata["query_factories"]["direct_example"]["outputs"] == ["one_column"]
assert metadata["derived"]["one_column"]["factory"] == "direct_example"
assert metadata["derived"]["one_column"]["selector"] == "direct_example()"
""",
        ],
        check=True,
    )


def test_another_profile_can_declare_conditional_columns_without_inventory_edits():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from dataclasses import dataclass
from pynbodyext.calculate import ProfilePost
from scripts.audit_registries import _posts
@dataclass(frozen=True)
class Example(ProfilePost[int], name="optional_field", requires=("count",),
              conditional_requires={"with_density": ("density",)}):
    with_density: bool = False
    def process(self, value):
        return len(value.x)
assert Example().requires == ("count",)
assert Example(with_density=True).requires == ("count", "density")
info = _posts()["profile.optional_field"]
assert info["requires"] == ["count"]
assert info["conditional_requires"] == {"with_density": ["density"]}
for bad in ({"missing": ("count",)}, {"flag": "count"}, {"flag": ("",)}):
    try:
        class Invalid(ProfilePost[int], name="bad_rule", conditional_requires=bad):
            flag = False
            def process(self, value):
                return 1
    except TypeError:
        pass
    else:
        raise AssertionError("Accepted an invalid dependency declaration")
assert "bad_rule" not in ProfilePost.available()
""",
        ],
        check=True,
    )


def test_audit_does_not_execute_or_serialize_default_factories():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import json
from dataclasses import dataclass, field
from pynbodyext.calculate import ProfilePost, query_factory
from scripts.audit_registries import inventory
def explode():
    raise AssertionError("An audit must not compute a default")
@dataclass(frozen=True)
class Example(ProfilePost[int], name="fixture_factory", requires=("count",)):
    weights: tuple = field(default_factory=explode)
    def process(self, value):
        return len(value.x)
class NoRepresentation:
    def __repr__(self):
        raise AssertionError("An audit must not call repr on an opaque default")
@query_factory
def opaque_factory(*, data=NoRepresentation(), sentinel=float("nan")):
    raise AssertionError("An audit must not construct a query")
report = json.loads(json.dumps(inventory(), allow_nan=False))
info = report["posts"]["profile.fixture_factory"]
assert info["defaults"] == {"weights": "<factory>"}
assert info["requires"] is None
assert report["query_factories"]["opaque_factory"]["defaults"] == {"data":"<default>", "sentinel":"<default>"}
""",
        ],
        check=True,
    )


def test_factory_outputs_link_back_to_their_registered_columns(inventory):
    factories = inventory["query_factories"]
    columns = inventory["derived"]
    name = Bin1D("rxy", nbins=1).queries.fourier(m=7).amplitude.name
    assert name in factories["fourier"]["outputs"]
    assert columns[name]["selector"].startswith("fourier(")
    for factory, metadata in factories.items():
        for field in metadata["outputs"]:
            assert columns[field]["factory"] == factory
            assert columns[field]["selector"]
    for field, metadata in columns.items():
        if "factory" in metadata:
            assert field in factories[metadata["factory"]]["outputs"]


@pytest.mark.parametrize(
    "operation",
    [
        "value.as_image",
        "value.as_profile",
        "value.bin_columns",
        "value.volume_plan",
        "value.observe",
        "value.observation_image",
        "value.voronoi_resample",
        "value.voronoi_resample_fields",
    ],
)
def test_adapter_examples_bind_the_declared_operation_without_particles(operation):
    from pynbodyext.calculate import Post

    owner = Post.qualified()[operation]
    doc = inspect.cleandoc(owner.__doc__)
    assert "Returns\n-------" in doc and "Notes\n-----" in doc
    example = doc.split("Examples\n--------", 1)[1]
    test = doctest.DocTestParser().get_doctest(example, {}, operation, inspect.getsourcefile(owner), 0)
    assert len(test.examples) >= 3 and operation in test.examples[-1].source
    outcome = doctest.DocTestRunner().run(test, clear_globs=False)
    assert outcome.failed == 0 and outcome.attempted == len(test.examples)
    assert test.globs["plan"].operation == operation
