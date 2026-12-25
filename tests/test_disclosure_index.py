"""Validate the generated index without maintaining a topic tree."""

import pytest

from scripts.build_disclosure import _index


def test_short_aliases_are_scoped_and_collisions_are_explicit():
    nodes = {
        f"registry/posts/{key}": {"kind": "registration", "title": key, "sections": {}, "implemented_by": key}
        for key in ("image.blur", "volume.blur")
    }
    index = _index(nodes, {})
    assert index["choices"]["blur"] == ["post/image.blur", "post/volume.blur"]
    assert index["choices"]["volume.blur"] == ["post/volume.blur"]


def test_tool_id_collision_preserves_both_source_locations_in_error():
    nodes = {
        f"api/pkg.{owner}.A": {
            "kind": "api",
            "title": "pkg." + owner + ".A",
            "implemented_by": "sys.A",
            "visibility": "export",
            "role": "calculator",
            "sections": {},
        }
        for owner in ("x", "y")
    }
    with pytest.raises(ValueError, match=r"calculator/A.*pkg.y.A.*pkg.x.A"):
        _index(nodes, {})


def test_single_column_shortcut_is_not_a_second_listing():
    nodes = {
        "registry/derived/q": {"kind": "registration", "details": {"hidden": False}, "sections": {}},
        "registry/query_factories/q": {"kind": "registration", "alias_of": "binnd/derived/q", "sections": {}},
    }
    index = _index(nodes, {})
    assert list(index["tools"]) == ["binnd/derived/q"]
    assert index["shortcuts"] == {"binnd/query/q": "binnd/derived/q"}
    with pytest.raises(ValueError, match="alias"):
        _index({"registry/query_factories/q": nodes["registry/query_factories/q"]}, {})
