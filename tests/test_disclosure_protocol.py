"""Test explicit scientific routing independently from legacy tables and file paths."""

import json

import pytest

from scripts.disclosure_protocol import collect_declarations, connect_routes

FAMILY = "measure/gas/flows"
TOOL = "pynbodyext.example.Burst"
RULE = {
    "family": FAMILY,
    "goal": "burst",
    "source": "particles",
    "requires": ["mass"],
    "checks": {"units": "Use physical stellar birth masses."},
    "scope": "This example requires a preselected age bin.",
}


def fixture(rule):
    return {
        "measure/gas": {"children": []},
        "api/" + TOOL: {
            "visibility": "export",
            "kind": "api",
            "summary": "Measure mass in one age bin.",
            "title": TOOL,
            "role": "measurement",
            "sections": {
                "Parameters": "field : str",
                "Returns": "float",
                "See Also": "ParamSum",
                "Notes": "Mass is additive.",
                "Examples": ">>> assert True",
                "Discovery": json.dumps(rule),
            },
        },
    }


def connect(nodes):
    routes, registrations = collect_declarations(nodes)
    connect_routes(nodes, {TOOL: "api/" + TOOL}, routes)
    return registrations


def test_create_new_family_and_derive_links_without_a_catalogue_edit():
    nodes = fixture({**RULE, "family_title": "Burst samples"})
    connect(nodes)
    assert nodes["measure/gas"]["children"] == [FAMILY]
    matrix = nodes[FAMILY]["matrix"]
    assert nodes[matrix]["children"] == [matrix + "/burst"]
    route = nodes[matrix + "/burst/particles"]
    assert route["details"]["entry"] == TOOL
    assert route["details"]["checks"] == RULE["checks"]
    assert route["section_links"]["Definition"] == "Notes"
    assert "Discovery" not in nodes["api/" + TOOL]["sections"]


@pytest.mark.parametrize(
    "error",
    [
        {"family": "measure/unknown/foo"},
        {"family": "measure/gas/../bad"},
        {"requires": ["mass", "mass"]},
        {"checks": {}},
        {"scope": " "},
        {"via": [TOOL], "how": "Use self"},
        {"requires_any": ["mass"]},
        {"entry": "impersonate"},
    ],
)
def test_reject_invalid_rule(error):
    with pytest.raises(ValueError):
        connect(fixture({**RULE, "family_title": "Burst samples", **error}))


def test_reject_duplicate_routes_and_invalid_or_ambiguous_json():
    rule = {**RULE, "family_title": "Burst samples"}
    with pytest.raises(ValueError, match="uplicate"):
        connect(fixture([rule, rule]))
    for text in ('{"goal":"x","goal":"y"}', "{}", "[]", "invalid", '["x"]'):
        nodes = fixture(None)
        nodes["api/" + TOOL]["sections"]["Discovery"] = text
        with pytest.raises(ValueError, match="Burst"):
            collect_declarations(nodes)


def test_registration_annotation_claims_one_existing_default_name():
    nodes = fixture({"registration": "registry/derived/sample_burst"})
    routes, registrations = collect_declarations(nodes)
    assert not routes
    assert registrations == {"registry/derived/sample_burst": "api/" + TOOL}
    nodes = fixture({"registration": "registry/derived/sample_burst"})
    nodes["api/" + TOOL]["visibility"] = "unlisted"
    with pytest.raises(ValueError, match="Burst"):
        collect_declarations(nodes)


def test_require_documented_composition_for_existing_family():
    new = fixture({**RULE, "family_title": "Burst samples"})
    connect(new)
    nodes = fixture({**RULE, "goal": "second_burst"})
    del nodes["api/" + TOOL]["sections"]["See Also"]
    nodes[FAMILY] = new[FAMILY]
    with pytest.raises(ValueError, match="See Also"):
        connect(nodes)
