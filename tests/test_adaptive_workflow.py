"""Adaptive calculator graphs, downstream flags, family partitions and immutable study receipts."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from test_adaptive_potential import scf, sphere, targets, truth

from pynbodyext import Database, StudyTable, properties as p
from pynbodyext.calculate import CalculatorBase, InMemoryResultStore, Pipeline, ValueCodec
from pynbodyext.filters import FamilyFilter


def mixed():
    s = pynbody.new(dm=128, star=64)
    x, m = sphere(len(s))
    s["pos"] = SimArray(x, "kpc")
    s["mass"] = SimArray(m, "Msol")
    s["iord"] = np.arange(len(s), dtype=np.int64)
    s["vel"] = SimArray(np.cross([0, 0, 20.0], x), "km s^-1")
    return s


def test_no_silent_changes_to_legacy_signatures():
    assert p.PotentialExpansion().signature_key == 'pe1:{"@properties.PotentialExpansion":{}}'
    assert p.CylindricalExpansion([0, 1, 2, 3], [-2, -1, 1, 2], 1).signature_key == (
        'pe1:{"@properties.CylindricalExpansion":{"heights":{"items":[-2,-1,1,2],"type":"tuple"},'
        '"radii":{"items":[0,1,2,3],"type":"tuple"},"softening":1}}'
    )


def test_signature_captures_settings_nested_filters_and_long_arrays():
    require_native()
    sim = mixed()
    points = targets()
    groups = {
        "stars": {"selection": FamilyFilter("star"), "candidates": [scf()]},
        "halo": {"selection": "dm", "candidates": [scf(0, 0), scf(3, 2, shrinkage=2.0)]},
    }
    kw = {"targets": points, "components": groups, "softening": "300 pc", "limits": {"force": 0.05}, "seed": 8}
    calc = p.AdaptiveExpansion(**kw)
    sig = calc.signature_key
    for setting in (
        {"softening": 0.2},
        {"kernel": "spline"},
        {"seed": 9},
        {"max_terms": 200},
        {"protect": (0,)},
        {"reference_theta": 0.2},
        {"reference_theta": "auto"},
        {"reference_limit": {"force": 0.01, "tangential": 0.05}},
        {"multipole_order": 4},
        {"reference_limit": 0.005},
        {"step": 0.01},
        {"force_floor": 0.01},
        {"limits": {"force": 0.04}},
        {"bootstrap": 6},
        {"targets": targets(offset=0.1)},
        {"frame": "tilted"},
        {"evaluations": 90},
        {"components": {**groups, "stars": {"selection": "star", "candidates": [scf(shrinkage=0.5)]}}},
        {"goal": "smooth", "reference": truth(np.vstack(list(points.values())))},
    ):
        assert p.AdaptiveExpansion(**(kw | setting)).signature_key != sig
    points["bar"][:] = 0
    groups["stars"]["candidates"][0]["nmax"] = 8
    fit = calc(sim)
    replay = CalculatorBase.from_key(sig)
    assert replay.signature_key == calc.signature_key == sig
    assert fit.quality["source"]["stars"]["count"] == 64
    assert fit.quality["source"]["halo"]["count"] == 128
    assert fit.quality["source"]["stars"]["settings"]["nmax"] == 3
    assert fit.quality["source"]["halo"]["softening"] == pytest.approx(0.3)
    np.testing.assert_allclose(fit.quality["targets"]["bar"], targets()["bar"])
    np.testing.assert_allclose(replay(sim).acceleration([1, 2, 3]), fit.acceleration([1, 2, 3]))


def calc_for(q=None):
    if q is None:
        q = targets()
    return p.AdaptiveExpansion(
        q,
        goal="smooth",
        reference=truth(np.vstack(tuple(q.values()))),
        candidates=[scf(0, 0), scf(2, 2)],
        limits={"force": 1.0e-11},
    )


def test_quality_follows_orbits_lines_stellar_components_and_tides():
    sim = mixed()
    fit = calc_for()
    orbit = p.OrbitIntegration([1, 0, 0], [0, 120, 0], dt=0.3, steps=640, source=fit)
    freq = p.OrbitFrequencies(source=orbit, classify=True, min_cycles=1.0)
    features = p.StellarKinematics(potential=fit, axis=(0, 0, 1))
    decomp = p.StellarDecomposition("circularity", source=features)
    report = p.PotentialQuality(source=fit)
    tides = p.PotentialTides([[1.0, 0, 0], [0.0, 1.0, 0]], step=".5 pc", source=fit)
    graph = Pipeline(
        {
            "field": fit,
            "quality": report,
            "orbits": orbit,
            "lines": freq,
            "features": features,
            "parts": decomp,
            "tides": tides,
        }
    )
    replay = CalculatorBase.from_key(graph.signature_key)
    assert replay.signature_key == graph.signature_key
    store = InMemoryResultStore(codec=ValueCodec(portable_only=True))
    run = replay.run(sim, store=store)
    result = store.fetch(run.store_ref).value
    model = result["field"]
    assert not model.quality["passed"]
    assert not result["quality"]["passed"]
    for name in ("orbits", "lines", "features", "tides"):
        assert result[name]["potential_quality"]["field_id"] == model.quality["field_id"]
        assert not result[name]["potential_quality"]["passed"]
    assert result["lines"].family.tolist() == ["unclassified"]
    assert np.isfinite(result["lines"].omega[0, 0])
    assert "potential_budget_failed" in result["parts"].features.warnings
    assert "potential_outside_sample" in result["parts"].features.warnings
    assert result["features"].in_sample_bounds.shape == (len(sim.star),)
    assert result["orbits"].in_sample_bounds.shape == (1,)
    np.testing.assert_allclose(result["tides"]["tensor"], model.tidal_tensor(tides.positions, step=0.0005))
    assert result["tides"]["eigenvalues"].shape == (2, 3)
    assert np.max(result["tides"]["step_error"]) < 1.0e-8
    encoded = json.dumps([graph.signature_key, ValueCodec(portable_only=True).encode(result)])
    code = """
import json,sys
from pynbodyext.calculate import CalculatorBase,ValueCodec
key,data=json.load(sys.stdin)
result=ValueCodec(portable_only=True).decode(data)
result["field"].check_quality()
assert not any(m.startswith("pynbodyext.extensions.properties.") for m in sys.modules)
assert CalculatorBase.from_key(key).signature_key==key
"""
    subprocess.run([sys.executable, "-c", code], text=True, input=encoded, check=True)


def test_pinned_adaptive_study_survives_offline_export(tmp_path):
    path = tmp_path / "fields.sqlite"
    output = tmp_path / "study.json"
    inputs = {}
    with Database(path) as db:
        handles = []
        for snap in (3, 4):
            sim = mixed()
            sim._filename = str(tmp_path / f"snapshot_{snap}")
            inputs[Path(sim.filename).name] = sim
            handles.append(db.register(sim, simulation="galaxy", snapshot=str(snap), loader="static"))
        db.bind_loader("static", lambda name: inputs[Path(name).name])
        fit = calc_for()
        study = db.study(objects=handles, calculations={"field": fit, "check": p.PotentialQuality(source=fit)})
        table = study.run()
        table.save(output)
        assert all(step.action == "reuse" for step in study.plan())
    offline = StudyTable.load(output)
    for key in offline.objects:
        cell = offline.cell(key, "field")
        assert cell.ref.record_ref == table.cell(key, "field").ref.record_ref
        assert cell.value.quality["passed"] == offline.cell(key, "check").value["passed"]


def test_screen_matched_circles_and_stencils_separately_from_target_coverage():
    from test_potential_quality import ring

    sample = {"inner": ring(0.85, -0.02), "outer": ring(1.15, 0.02)}
    model = p.fit_adaptive_potential(mixed(), targets=sample, goal="smooth", reference=truth, candidates=scf(0, 0))
    assert model.quality["passed"]
    stars = pynbody.new(star=3)
    stars["pos"] = SimArray(np.tile([1.0, 0.0, 0.0], (3, 1)), "kpc")
    speed = np.sqrt(-float(model.acceleration([1, 0, 0])[0]))
    v = np.zeros((3, 3))
    v[:, 1] = speed * np.array([1.0, 0.4, 1.4])
    stars["vel"] = SimArray(v, "km s^-1")
    stars["mass"] = SimArray(np.ones(3), "Msol")
    stars["iord"] = np.arange(3)
    features = p.StellarKinematics(potential=model, axis=(0, 0, 1))(stars)
    assert features.valid.all() and features.in_sample_bounds.all()
    assert features.circle_in_sample_bounds.tolist() == [True, False, False]
    assert "potential_circle_outside_sample" in features.decompose("circularity").features.warnings
    tilted = p.StellarKinematics(potential=model, axis=(0, 1, 0))(stars)
    assert tilted.valid.all() and not tilted.circle_in_sample_bounds.any()
    q = np.array([[1, 0, 0], [1, 0, 0.015], [1, 0, 0.05]])
    tide = model.tidal_diagnostics(q, step=0.002)
    assert tide["in_sample_bounds"].tolist() == [True, True, False]
    assert tide["stencil_in_sample_bounds"].tolist() == [True, False, False]
    assert not model.tidal_diagnostics(q[0], step=0.006)["stencil_in_sample_bounds"]
