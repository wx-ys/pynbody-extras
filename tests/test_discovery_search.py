"""Exercise scientific lookup with plain language and no internal catalogue access."""

import json

import pytest

from pynbodyext import disclose


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("stellar bar smooth window", "measure/bars/window/stars"),
        ("net mass outflow shell", "measure/gas/flows/matrix/shell_flux/particles"),
        (
            "match catalogues shared particle IDs",
            "measure/catalogues/crossmatch/matrix/link_objects/shared_particle_ids",
        ),
        ("first infall sampled frames", "measure/histories/assembly/matrix/first_entry/sampled_frames"),
        ("lensing convergence particles", "measure/projection/lensing/matrix/convergence/particles"),
        ("periodic velocity power spectrum", "measure/fields/velocity_spectrum/matrix/spectrum/periodic_velocity"),
        ("HDF5 fixed profile", "measure/statistics/particle_chunks/matrix/fixed_profiles/hdf5_shards"),
    ],
)
def test_short_scientific_phrases_offer_paths_without_choosing(phrase, expected):
    answer = disclose(query=phrase, routes=True, limit=3)
    assert answer["kind"] == "search" and answer["assessment"]["status"] == "choose"
    assert expected in [row["path"] for row in answer["children"]]
    assert len(json.dumps(answer, ensure_ascii=False)) < 1600
    for row in answer["children"]:
        assert row["kind"] == "route" and "details" not in row
        route = disclose(row["path"], level=2)
        assert route["assessment"]["status"] == "verify"
        detail = route["details"]
        assert route["signature"] == disclose(detail["entry"], level=2)["signature"]
        assert "requires" not in row and row["entry"] == detail["entry"]
        assert row["action"] == detail["action"]


def test_root_explains_how_to_use_search_and_separate_evidence():
    hint = disclose()["hint"]
    assert all(k in hint for k in ("routes=True", "query", "section", "fields", "checks"))
    with pytest.raises(ValueError, match="section"):
        disclose("measure/bars/window/stars", section="Example", fields=["mass"])
    with pytest.raises(ValueError, match="query"):
        disclose("measure", goal="infall")


def test_route_search_is_scoped_pageable_and_independent_of_api_search():
    params = {"query": "spectrum", "routes": True}
    ppv = "measure/projection/ppv"
    complete = disclose(ppv, **params)
    assert complete["total"] >= 2
    assert all(c["path"].startswith(ppv + "/") for c in complete["children"])
    seen = []
    for i in range(complete["total"]):
        page = disclose(ppv, **params, limit=1, offset=i)
        seen.extend(page["children"])
        if i + 1 < complete["total"]:
            assert page["next_offset"] == i + 1
    assert seen == complete["children"]
    seen[0].clear()
    assert disclose(ppv, **params)["children"][0]["entry"]
    shared = disclose("measure/dynamics", query="smooth window", routes=True)
    assert "measure/bars/window/stars" in {c["path"] for c in shared["children"]}
    assert not disclose("measure/gas", query="DehnenBar", routes=True)["children"]
    empty = disclose(query="quuxxyz", routes=True)
    assert not empty["children"] and empty["assessment"]["status"] == "unlisted"
    assert "hint" in empty and "next" not in empty
    assert disclose(query="DehnenBar")["children"][0]["kind"] == "api"
    for args in ({"routes": True}, {"query": "x", "routes": 1}, {"query": "x", "routes": True, "fields": []}):
        with pytest.raises(ValueError):
            disclose(**args)


@pytest.mark.parametrize(
    ("entry", "alias", "heading"),
    [
        ("DehnenBar", "Example", "Examples"),
        ("first_infall", "Definition", "Notes"),
        ("first_infall", "Output", "Returns"),
        ("iter_hdf5_particles", "Output", "Yields"),
        ("velocity_spectrum", "Inputs", "Parameters"),
        ("ppv_spectrum", "Composition", "See Also"),
    ],
)
def test_route_headings_follow_the_corresponding_api_text(entry, alias, heading):
    api = "pynbodyext.properties." + entry
    page = disclose(api, section=alias, start=2, max_chars=32)
    assert page["section"] == alias and page["source_section"] == heading
    assert page["lang"] == "en"
    assert page["content"] == disclose(api, section=heading, start=2, max_chars=32)["content"]
    with pytest.raises(KeyError):
        disclose(api, section="Missing heading")


def test_exact_unscoped_identifiers_require_a_unique_route():
    answer = disclose(goal="peak", source="profile", fields=["A2", "angle2"])
    assert answer == disclose("measure/bars/peak/profile", fields=["A2", "angle2"])
    multiple = disclose(goal="ray", source="particles")
    assert multiple["assessment"]["status"] == "choose" and multiple["total"] == 2
    assert all(c["kind"] == "route" for c in multiple["children"])
    with pytest.raises(ValueError):
        disclose(goal="ray", source="particles", fields=[])
    with pytest.raises(ValueError, match="query"):
        disclose(goal="fake", source="particles")


@pytest.mark.parametrize(
    ("phrase", "goal", "source"),
    [
        ("angle directed spin vectors", "misalignment", "vectors"),
        ("periodic projected cylinder companion", "companions", "projected_cylinder"),
        ("column density covering fraction particles", "covering_fraction", "particles"),
        ("area covering fraction", "covering_fraction", "column_map"),
    ],
)
def test_english_scientific_terms_find_the_corresponding_input(phrase, goal, source):
    hits = disclose(query=phrase, routes=True, limit=3)
    assert (goal, source) in {(row["goal"], row["source"]) for row in hits["children"]}


def test_cooling_time_needs_specific_energy_in_addition_to_the_rate():
    family = "measure/gas/species"
    rate = disclose(family, goal="signed_cooling", source="gas", level=2)["details"]["requires"]
    assert "thermal_field" not in rate
    times = disclose(family, goal="cooling_time", source="gas", fields=rate)
    assert times["assessment"]["missing"] == ["thermal_field"]
    electron = disclose(family, goal="cooling_time", source="electron_coefficient", fields=rate + ["thermal_field"])
    assert electron["assessment"]["missing"] == ["electron_field"]
    assert "cooling_time" in disclose(times["path"], section="Example")["content"]
