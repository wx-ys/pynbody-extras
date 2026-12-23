"""Keep authoring failures visible before a catalogue is packed."""

import pytest

from scripts.disclosure_matrices import load_matrix, make_route


def test_duplicate_goal_keys_in_a_source_are_rejected(tmp_path):
    data = tmp_path / "sample.json"
    data.write_text('{"family":{"mass": {}, "mass": {}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="mass"):
        load_matrix(data)


@pytest.mark.parametrize(
    "error",
    [
        {"requires": []},
        {"requires": ["mass", "mass"]},
        {"checks": {}},
        {"checks": {"frame": ["English only"]}},
        {"scope": ["", "说明"]},
        {"via": ["ParamSum"]},
        {"via": ["Unknown"], "how": ["Sum", "求和"]},
        {"how": ["Sum", "求和"]},
        {"entry": "ParticleRecord"},
        {"entry": "Other"},
        {"requires_any": ["foo"]},
        {"via": ["ParamSum"], "how": ["Sum", "求和"]},
    ],
)
def test_invalid_cell_does_not_silently_drop_a_constraint(error):
    api = {
        "visibility": "export",
        "role": "measurement",
        "sections": {"Examples": ">>> x", "Notes": "sum", "Returns": "float"},
    }
    nodes = {"sum": api, "other": api, "record": {**api, "role": "record"}}
    aliases = {
        "pynbodyext.properties.ParamSum": "sum",
        "pynbodyext.properties.ParticleRecord": "record",
        "pynbodyext.properties.Other": "other",
    }
    spec = {
        "entry": "ParamSum",
        "requires": ["mass"],
        "checks": {"frame": ["Rest frame", "静止系"]},
        "scope": ["Sum", "求和"],
        **error,
    }
    with pytest.raises(ValueError):
        make_route(nodes, aliases, ["sum", "record"], "mass", "particles", ["Total", "总量"], spec)
