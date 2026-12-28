"""Verify the build-time catalogue against the audit and the public calling conventions."""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def routes(disclosure_records):
    aliases = {}
    for key, record in disclosure_records.items():
        for name in record["aliases"]:
            assert name not in aliases, (name, key, aliases.get(name))
            aliases[name] = key
    return {name: disclosure_records[key] for name, key in aliases.items()}


def test_disclosure_preserves_the_inventory_and_its_documentation_gaps(disclosure_records):
    with (ROOT / "docs/agent/inventory.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["definition"]: row for row in csv.DictReader(stream)}
    assert rows.keys() == disclosure_records.keys()
    for key, row in rows.items():
        record = disclosure_records[key]
        for field in ("role", "visibility", "summary", "documentation"):
            assert record[field] == row[field], key
        assert set(row["exports"].split()) <= set(record["aliases"]), key
        assert record["attributes"] == row["attributes"].split(), key
        if row["documentation"] in ("missing", "n/a"):
            assert not record["sections"], key
    assert disclosure_records["pynbodyext.calculate.bins.nodes._BinNodeBase.execute"]["summary"].endswith(".")
    assert all(r["summary"] for r in disclosure_records.values() if r["visibility"] == "member")
    assert disclosure_records["pynbodyext.__version__"]["signature"] == ""


def test_public_paths_follow_the_first_real_owner_in_the_mro(disclosure_records, routes):
    assert routes["pynbodyext.Database.close"] is routes["pynbodyext.database.Database.close"]
    assert routes["pynbodyext.Database.checkpoint"]["signature"] == "(mode='passive')"
    run = routes["pynbodyext.properties.FourierModes.run"]
    assert run is disclosure_records["pynbodyext.calculate.nodes.mixins._CalculatorRunMixin.run"]
    assert run["signature"].startswith("(sim, options=None, *, sim_identity=None, ")
    assert run["signature"].endswith("**overrides)")
    assert routes["pynbodyext.properties.FourierModes.declared_dependencies"]["signature"] == "()"
    assert routes["pynbodyext.calculate.Field2D.image"] is not routes["pynbodyext.calculate.BinsArray.image"]
    assert routes["pynbodyext.calculate.BinsArray.image"]["sections"]["Returns"].startswith("ImageData")
    assert routes["pynbodyext.properties.surface_transport"]["role"] == "function"
    assert disclosure_records["pynbodyext.extensions.postprocessors.surface_transport"]["role"] == "module"


def test_effective_signature_and_scientific_sections_remain_separate(routes):
    modes = routes["pynbodyext.properties.FourierModes"]
    assert modes["signature"] == "(bins, *, modes=(0, 1, 2, 3, 4, 5, 6), min_particles=1, pattern_speed=True)"
    assert "rest frame" in modes["sections"]["Description"]
    assert "exp(-i m phi)" in modes["sections"]["Notes"]
    assert ">>>" in modes["sections"]["Examples"] and ">>>" not in modes["sections"]["Notes"]
    bar = routes["pynbodyext.properties.BarStructure"]
    assert bar["signature"].endswith("min_bins=2, *, source)")
    assert bar["parameters"][-1] == "source"
    result = routes["pynbodyext.properties.DehnenResult"]
    assert result["signature"] == "?"
    assert "pattern_speed_error" in result["attributes"]
    assert "pattern_speed_error" in result["sections"]["Attributes"]
    assert "radial" in routes["pynbodyext.properties.bar_structure"]["sections"]["Notes"]


def test_member_annotations_follow_source_and_bound_parameters(disclosure_records, routes):
    assert routes["pynbodyext.calculate.SavedBins.edges"]["annotations"] == {"return": "np.ndarray"}
    execute = routes["pynbodyext.calculate.Bin1D.execute"]
    assert execute is routes["pynbodyext.calculate.bins.Bin1D.execute"]
    assert execute is routes["pynbodyext.calculate.BinND.execute"]
    assert routes["pynbodyext.calculate.per_bin"] is routes["pynbodyext.calculate.bins.per_bin"]
    assert execute["annotations"] == {"ctx": "ExecutionContext", "input": "NodeInput", "return": "BinNDResult"}
    assert execute["signature"] == "(ctx, input)"
    image = routes["pynbodyext.calculate.BinsArray.image"]
    assert image["implemented_by"].endswith("BinsArray._image")
    assert image["annotations"] == {"return": "ImageData"}
    assert routes["pynbodyext.properties.FourierModes.run"]["annotations"]["overrides"] == "Unpack[RunOptionKwargs]"
    assert "annotations" not in routes["pynbodyext.filters.Sphere.calculate"]
    for record in disclosure_records.values():
        if "annotations" in record:
            assert record["role"] in {"method", "property"}
            assert record["annotations"] and set(record["annotations"]) <= {*record["parameters"], "return"}


def test_signatures_have_no_process_specific_representations(disclosure_records, routes):
    signatures = " ".join(row["signature"] for row in disclosure_records.values())
    assert not re.search(r"0x[0-9a-fA-F]{6,}|[A-Za-z]:[\\/]", signatures)
    assert "kernel=KernelKind.No" in routes["pynbodyext.gravity.Gravity"]["signature"]
    assert "kernel=_INHERIT" in routes["pynbodyext.calculate.bins.SphRender.__call__"]["signature"]
    assert json.loads(json.dumps(disclosure_records)) == disclosure_records


def test_importing_the_collector_does_not_require_scientific_packages():
    subprocess.run(
        [sys.executable, "-S", "-c", "import sys, scripts.disclosure_api; assert 'pynbodyext' not in sys.modules"],
        check=True,
        cwd=ROOT,
    )
