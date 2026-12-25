"""Verify independently readable science and examples for every selected operation."""

import ast
import doctest
import inspect

import pytest

from pynbodyext import disclose


@pytest.mark.parametrize("scope", ["api", "registry"])
def test_all_selected_operations_have_substantive_independent_details(scope):
    entries = disclose(scope, role="all", compact=True, limit=None, include_hidden=True)
    gaps = []
    for path, summary in entries.items():
        science = disclose(path, level=3, max_chars=16000)
        example = disclose(path, level=4, max_chars=16000)
        if not science.get("content") or science["content"].strip() in (summary, "Notes\n" + summary):
            gaps.append((path, "science"))
        if ">>>" not in example.get("content", ""):
            gaps.append((path, "examples"))
        if not gaps:
            assert "unavailable" not in science and "unavailable" not in example
    assert not gaps, (len(gaps), gaps[:5])


def test_shared_material_keeps_the_correct_scientific_receiver():
    for owner, other in (("RadialMassFlux", "FourierModes"), ("FourierModes", "RadialMassFlux")):
        path = "pynbodyext.properties." + owner
        for member in ("calculate", "run"):
            for level in (3, 4):
                page = disclose(path + "." + member, level=level)
                assert page["owner"] == path
                assert page["origin"] in ("member", "owner", "contract")
                if page["origin"] == "owner":
                    assert page["source"] == path
                    assert other not in page["content"]
        assert owner in disclose(path + ".calculate", level=4)["content"]
    canonical = disclose("pynbodyext.properties.FourierModes.run")["path"]
    assert disclose(canonical, level=4).get("source") != "pynbodyext.properties.FourierModes"


def test_member_and_registration_sections_roundtrip_and_paginate():
    for path in (
        "pynbodyext.properties.PPVCube.position_velocity",
        "pynbodyext.properties.EvolutionEvent.fractional_change",
        "registry/derived/angle2",
        "registry/posts/profile.bar",
        "registry/statistics/icdf50",
    ):
        for level, section in [(3, "Definition"), (4, "Example")]:
            expected = disclose(path, level=level, max_chars=16000)
            part = disclose(path, section=section, max_chars=16000)
            assert part["content"] and part["content"] in expected["content"]
            pieces = []
            start = 0
            while True:
                page = disclose(path, level=level, max_chars=77, start=start)
                pieces.append(page["content"])
                if "next_start" not in page:
                    break
                start = page["next_start"]
            assert "".join(pieces) == expected["content"]
        assert "content" not in disclose(path)


def test_member_access_examples_distinguish_values_from_calls():
    for path, access in [
        ("pynbodyext.properties.EvolutionEvent.fractional_change", ".fractional_change"),
        ("pynbodyext.properties.ClumpTree.mask", ".mask("),
        ("pynbodyext.calculate.BinAxis.annulus_area", ".annulus_area"),
        ("pynbodyext.viz.XRayMaps.hardness", ".hardness("),
    ]:
        text = disclose(path, level=4)["content"]
        assert access in text and ".fractional_change(" not in text and ".annulus_area(" not in text


def test_generated_access_examples_parse_and_bind():
    from importlib import import_module

    from scripts.disclosure_api import api_records
    from scripts.disclosure_members import access_example

    parser = doctest.DocTestParser()
    checked = 0
    for name, record in api_records().items():
        if record["visibility"] != "member" or record["sections"].get("Examples"):
            continue
        module, owner, member = name.rsplit(".", 2)
        obj = getattr(import_module(module), owner)
        raw = inspect.getattr_static(obj, member)
        text = access_example(name, raw, record)
        prompts = parser.get_examples(text)
        assert prompts, name
        for prompt in prompts:
            ast.parse(prompt.source)
        checked += 1
    assert checked > 1000


def test_owner_examples_defer_to_explicit_member_docs_and_keep_geometry():
    axis = "pynbodyext.calculate.BinAxis"
    centers = disclose(axis + ".centers", level=4)
    assert centers["origin"] == "member" and ".centers" in centers["content"]
    for method in ("assign",):
        example = disclose(axis + "." + method, level=4)
        assert example["origin"] == "owner" and example["source"] == axis
        assert "axis." + method in example["content"]
    assert "max - min" in disclose(axis + ".widths", level=3)["content"]
    for level in (3, 4):
        assert disclose(axis + ".annulus_area", level=level)["origin"] == "member"
    dependencies = disclose("pynbodyext.properties.FourierModes.declared_dependencies", level=3)
    assert "particle fields" in dependencies["content"] and "azimuth" not in dependencies["content"]


@pytest.mark.parametrize("name", ["pynbodyext.calculate.Bin1D", "pynbodyext.properties.FourierModes.run"])
def test_api_prefix_also_accepts_a_public_alias(name):
    for level in range(6):
        assert disclose("api/" + name, level=level) == disclose(name, level=level)
    assert disclose("api/" + name, section="Example") == disclose(name, section="Example")


def test_standalone_scientific_context():
    assert "N/L**2" in disclose("pynbodyext.properties.neighbour_density", level=3)["content"]
    assert "(hard - soft)/(hard + soft)" in disclose("pynbodyext.viz.XRayMaps.hardness", level=3)["content"]
    assert "temp.icdf50@mass" in disclose("registry/statistics/icdf50", level=4)["content"]
