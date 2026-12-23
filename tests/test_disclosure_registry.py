"""Check the short descriptions shown before a registry entry's full contract."""

import pytest


@pytest.fixture(scope="module")
def summaries():
    from scripts.build_disclosure import _api, _registries
    from scripts.disclosure_protocol import collect_declarations

    nodes = {}
    aliases = _api(nodes)
    _, declared = collect_declarations(nodes)
    _registries(nodes, aliases, declared)
    return {tuple(key.split("/")[1:]): leaf["summary"] for key, leaf in nodes.items() if leaf["kind"] == "registration"}


def test_every_registration_has_one_short_sentence(summaries):
    assert summaries
    for key, sentence in summaries.items():
        assert sentence.endswith(".") and ". " not in sentence and "\n" not in sentence, key
        assert 4 <= len(sentence.split()) <= 26 and len(sentence) <= 175, key
        assert not sentence.startswith(("Registered ", "Built-in ")), key


def test_summaries_distinguish_estimators_and_receivers(summaries):
    assert "m=2" in summaries["derived", "A2"]
    assert "m=6" in summaries["derived", "pattern_speed6"]
    assert "phase" in summaries["derived", "angle3"].lower()
    assert "density" in summaries["derived", "lensing_sigma"].lower()
    assert summaries["derived", "vcirc"] != summaries["derived", "v_circ"]
    assert (
        summaries["derived", "free_fall_ratio_of_means"] != summaries["derived", "free_fall_mean_cooling_to_free_fall"]
    )
    assert "image" in summaries["posts", "image.smooth"].lower()
    assert "cartesian" in summaries["posts", "volume.smooth"].lower()
    assert "velocity" in summaries["query_factories", "kinematics"].lower()
    assert "cumulative" in summaries["statistics", "icdf50"].lower()
    assert "interpolat" in summaries["statistics", "median"].lower()
    assert "weight" in summaries["syntax", "pipeline"].lower()
    assert "display" in summaries["image_views", "display"].lower()
    assert "edge" in summaries["axes", "algorithms"].lower()
    assert "base" in summaries["transforms", "log10"].lower()


def test_post_description_follows_audited_implementation_alias():
    from scripts.disclosure_registry import registration_summary

    text = "Measure a named aperture in detector order."
    nodes = {"api/owner": {"summary": text}}
    metadata = {"implementation": "public.Operation"}
    assert registration_summary("posts", "image.aperture", metadata, nodes, {"public.Operation": "api/owner"}) == text
