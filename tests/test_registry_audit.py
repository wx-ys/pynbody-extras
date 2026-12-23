"""Check the built-in registry inventory against public discovery and recipe behavior."""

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
    rings = Bin1D("rxy").queries
    for name in ("A2", "pattern_speed2", "density", "toomre_q_star", "los_velocity"):
        info = rings.describe(name)
        assert columns[name]["hidden"] is False
        assert "available" not in columns[name]
        for key in ("version", "axis", "ndim", "coordinates", "requires", "particles", "allow_sph", "defaults"):
            assert columns[name][key] == json.loads(json.dumps(info[key]))
    assert columns["gas_fraction"]["has_condition"]
    assert "vel" not in columns["A2"]["particles"]
    assert "vel" in columns["pattern_speed2"]["particles"]
    assert not Bin1D("x", alias="rxy").queries.describe("A2")["available"]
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
    queries = Bin1D("x").queries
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
    assert posts["profile.bar"]["pattern_speed_requires"] == list(bar(pattern_speed=True).requires)
