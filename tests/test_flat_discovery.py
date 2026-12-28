"""Acceptance checks for the protocol catalogue approved in ADR-069."""

import json
import subprocess
import sys

import pytest

from pynbodyext import disclose


def test_default_is_a_flat_dictionary_with_roundtrippable_keys():
    table = disclose()
    assert "calculator/BinND" in table and "post/profile.bar" in table
    assert len(table) >= 297
    assert all(isinstance(text, str) and text.endswith(".") for text in table.values())
    assert list(table) == disclose(level=0) == sorted(table)
    for key, summary in table.items():
        assert disclose(key)["id"] == key
        assert disclose(key)["summary"] == summary
        for level in (2, 3, 4, 5):
            result = disclose(key, level=level)
            assert "unavailable" not in result
            json.dumps(result, allow_nan=False)


def test_kind_and_system_are_independent():
    for kind, name in [("filter", "Sphere"), ("transformer", "AlignVec"), ("calculator", "ImageClumps")]:
        assert kind + "/" + name in disclose(kind=kind)
    assert "calculator/ProfilePlan" in disclose(system="profile")
    assert "post/image.clumps" in disclose(system="image", kind="post")
    assert disclose("post/profile.bar", level=2)["details"]["conditional_requires"] == {
        "pattern_speed": ["pattern_speed2"]
    }
    with pytest.raises(KeyError, match="image.smooth"):
        disclose("smooth")
    with pytest.raises(KeyError, match="calculator/ImageClumps"):
        disclose("ImageClumps")
    with pytest.raises(KeyError):
        disclose("measure/gas")


def test_hidden_keys_are_only_reached_deliberately():
    hidden = "binnd/derived/fourier_amplitude"
    assert hidden not in disclose()
    assert hidden in disclose(kind="derived", include_hidden=True)
    assert disclose(hidden, level=2)["details"]["hidden"]
    assert "A2" in disclose("binnd/query/fourier", level=2)["details"]["outputs"]
    assert disclose("binnd/derived/A2", level=2)["details"]["factory"] == "fourier"
    with pytest.raises(KeyError):
        disclose("fourier_amplitude")


def test_derived_selection_matches_clean_hosts_and_excludes_runtime_plugins():
    # Other tests and interactive callers can extend the live registry. Compare
    # all geometries before introducing an extra column in this fresh process.
    code = """
from pynbodyext import disclose
from pynbodyext.calculate import Bin1D, derived

for axes in (("r",), ("rxy",), ("x",), ("x", "y"), ("y", "x"), ("x", "y", "z")):
    plan = Bin1D(axes[0], edges=[0, 1, 2])
    for key in axes[1:]:
        plan = plan @ Bin1D(key, edges=[0, 1, 2])
    expected = {"binnd/derived/" + key for key in plan.queries.names()}
    assert set(disclose(axes=axes)) == expected, axes

@derived(version=1, requires=("count",))
def temporary_counts(grid):
    return grid["count"]

assert "temporary_counts" in Bin1D("x", nbins=1).queries.names()
assert "binnd/derived/temporary_counts" not in disclose(include_hidden=True)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_flat_selection_is_offline():
    code = """
import sys
from pynbodyext import disclose
assert "filter/Sphere" in disclose()
assert disclose("post/profile.bar",level=4)["content"]
assert "A2" in disclose("binnd/query/fourier",level=2)["details"]["outputs"]
assert not {"numpy","pynbody","sqlalchemy","pynbodyext.calculate"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", code], check=True)


def test_registry_index_can_explain_its_scope_and_counts():
    assert disclose("registry", section="Scope")["content"]
    assert disclose("registry", level=2)["details"]["posts"] == len(disclose(kind="post"))
    with pytest.raises(KeyError, match="Unknown section"):
        disclose("registry/derived", section="Missing")
