"""Adaptive field persistence, integrity and fixed-basis comparisons."""

import json
import subprocess
import sys

import numpy as np
import pytest
from test_adaptive_potential import scf, sphere, targets, truth

from pynbodyext.analysis.adaptive import fit_adaptive_potential
from pynbodyext.analysis.potential import PotentialModel, fit_potential
from pynbodyext.calculate import ValueCodec


def fitted():
    x, m = sphere(1000)
    return fit_adaptive_potential(
        x,
        m,
        targets=targets(),
        validation=targets(15, 0.417),
        goal="smooth",
        reference=truth,
        frame="same chart",
        bootstrap=12,
        seed=57,
        candidates=[scf(4, 3, shrinkage=2.0)],
    )


def test_version_one_preserved_and_two_round_trips_exactly_in_cold_source_only_process(tmp_path):
    old = fit_potential(*sphere(200), nmax=2, lmax=0)
    legacy = tmp_path / "old.npz"
    old.save(legacy)
    with np.load(legacy, allow_pickle=False) as data:
        assert data["version"] == 1 and "quality" not in data
    assert set(PotentialModel.load(legacy)) == {"gravity", "components"}
    model = fitted()
    path = tmp_path / "selected.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert data["version"] == 2
        assert all(not data[k].dtype.hasobject for k in data.files)
    stored = PotentialModel.load(path)
    codec = ValueCodec(portable_only=True)
    assert codec.content_hash(stored) == codec.content_hash(model)
    assert "quality" not in stored + old
    assert stored.quality["source"]["all"]["seed"] == 57
    with pytest.raises(FileExistsError):
        stored.save(path)
    code = """
import json, sys
sys.modules["pynbodyext._native"]=None
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.analysis.potential_quality import replay_quality
from pynbodyext.calculate import ValueCodec
model=PotentialModel.load(sys.argv[1])
assert not any(m.startswith("pynbodyext.extensions.properties.") for m in sys.modules)
core=replay_quality(model)["regions"]["core"]
print(json.dumps([ValueCodec(portable_only=True).content_hash(model),core["force"]["p95"],core["angular_resolution"]]))
"""
    out = subprocess.run([sys.executable, "-c", code, str(path)], text=True, capture_output=True, check=True)
    digest, p95, band = json.loads(out.stdout.strip().splitlines()[-1])
    assert digest == codec.content_hash(model)
    core = model.quality["validation"]["regions"]["core"]
    assert p95 == pytest.approx(core["force"]["p95"], rel=1e-9)
    assert band["count"] == 15 and band["mmax"] == 3
    assert band["residual_rms"] == pytest.approx(core["angular_resolution"]["residual_rms"], rel=1e-9)
    np.testing.assert_allclose(band["minimum_rms_by_m"], core["angular_resolution"]["minimum_rms_by_m"], atol=1e-10)


def test_stale_quality_and_wrong_archive_envelopes_cannot_be_reused(tmp_path):
    model = fitted()
    path = tmp_path / "model.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as data:
        fields = dict(data)
    for extra in (
        {"version": 1},
        {"quality": np.ones((1, 2))},
        {"quality": np.frombuffer(b'{"__kind":"opaque"}', dtype=np.uint8)},
        {"c0_coefficients": fields["c0_coefficients"] * 1.1},
    ):
        np.savez(path, **(fields | extra))
        with pytest.raises(ValueError):
            PotentialModel.load(path)
    fields.pop("quality")
    np.savez(path, **fields)
    with pytest.raises(ValueError):
        PotentialModel.load(path)
    model.components[0]["coefficients"][0, 0] *= 1.01
    with pytest.raises(ValueError, match="quality"):
        model.save(tmp_path / "stale.npz")


def test_comparison_uses_raw_matching_coefficients_in_identical_charts():
    model = fitted()
    x, m = sphere(500, seed=95)
    args = {
        "targets": targets(),
        "goal": "smooth",
        "reference": truth,
        "candidates": model.quality["source"]["all"]["settings"],
    }
    other = fit_adaptive_potential(x, m, **args, frame="same chart")
    difference = model.coefficient_difference(other)
    a, b = [field.quality["source"]["all"]["statistics"]["raw"] for field in (model, other)]
    np.testing.assert_array_equal(difference[0], b - a)
    with pytest.raises(ValueError, match="frame"):
        model.coefficient_difference(fit_adaptive_potential(x, m, **args, frame="different"))
    with pytest.raises(ValueError, match="basis"):
        model.coefficient_difference(
            fit_adaptive_potential(x, m, **(args | {"candidates": scf(4, 3, scale_radius=2)}), frame="same chart")
        )


def test_differently_spaced_rings_still_cannot_reuse_a_target():
    with pytest.raises(ValueError, match="disjoint"):
        fit_adaptive_potential(
            *sphere(400),
            targets=targets(),
            validation=targets(15, 0.4),
            goal="smooth",
            reference=truth,
            candidates=scf(),
        )
