"""Gravity settings and compact receiver charts for live and saved virial moments."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

require_native()

from pynbodyext.calculate import CalculatorBase, ValueCodec
from pynbodyext.gravity import Gravity, KernelKind
from pynbodyext.properties import GasVirial, GravitationalTorque, TensorVirial, VirialFromTorque, VirialResult

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")


def _particles():
    # Stars straddle a seam. Dark matter and gas span more than half a box.
    sim = pynbody.new(dm=22, gas=8, star=9, order="dm,gas,star")
    rng = np.random.default_rng(216)
    xyz = rng.uniform(0, 16, (len(sim), 3))
    xyz[-9:] = rng.uniform(-0.7, 0.7, (9, 3)) % 16
    sim["pos"] = SimArray(xyz, "kpc")
    sim["vel"] = SimArray(rng.normal(0, 8, (len(sim), 3)), "km s^-1")
    sim["mass"] = SimArray(rng.uniform(1e5, 1e6, len(sim)), "Msol")
    sim["iord"] = np.arange(len(sim), dtype=np.uint64) + np.uint64(2**63 + 15)
    return sim


@pytest.mark.parametrize("method", ["ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"])
def test_periodic_virial_uses_full_sources_and_compact_receivers(method):
    sim = _particles()
    mesh = method in ("pm", "p3m", "treepm", "fmmpm")
    softening = 0 if method == "pm" else {"gas": "80 pc", "star": "125 pc", "dm": "200 pc"}
    settings = {"mesh": 32, "assignment": "pcs", "interlace": True} if mesh else {}
    if mesh and method != "pm":
        settings["split_scale"] = "625 pc"
    opts = dict(
        sources=["dm", "gas", "star"],
        target="star",
        id_field="iord",
        method=method,
        box_size="16000 pc",
        kernel="spline",
        softening=softening,
        theta=0,
        threads=1,
        check=4,
        **settings,
    )
    live = TensorVirial(**opts)
    result = CalculatorBase.from_key(live.signature_key)(sim)
    assert result.gravity.boundary == "periodic" and not result.gravity.compact
    assert result.gravity.check_method == "ewald"
    assert result.gravity.uncovered_sources == 0
    assert result.gravity.overlap.tolist() == [0, 0, 9]
    assert result.gravity.solver_info["dm"]["method"] == method
    torque = GravitationalTorque(**opts)
    saved = VirialFromTorque(source=torque)(sim)
    assert saved.gravity.boundary == "periodic" and saved.gravity.check_method == "ewald"
    assert saved.gravity.solver_info["star"]["method"] == method
    np.testing.assert_array_equal(saved.W, result.W)
    np.testing.assert_array_equal(saved.gravity.check_indices, result.gravity.check_indices)

    # Compare to an independent, dense mass moment on the unwrapped receivers.
    pos = np.asarray(sim["pos"])
    rows = np.arange(len(sim) - 9, len(sim))
    h = np.repeat([0.2, 0.08, 0.125], [22, 8, 9]) if method != "pm" else np.zeros(len(sim))
    g = Gravity(pos, sim["mass"], h, KernelKind.Spline)
    kw = dict(settings)
    if "split_scale" in kw:
        kw["split_scale"] = 0.625
    a = g.solve(
        pos[rows],
        method=method,
        box_size=16,
        source_indices=rows,
        target_softening=h[rows],
        theta=0,
        quantities="acceleration",
        threads=1,
        **kw,
    ).acceleration
    m = np.asarray(sim.star["mass"])
    r = np.where(pos[rows] > 8, pos[rows] - 16, pos[rows])
    r -= np.average(r, axis=0, weights=m)
    work = G * (m * r.T) @ a
    np.testing.assert_allclose(result.W_total, (work + work.T) / 2, rtol=3e-11, atol=1e-5)
    if mesh:
        assert TensorVirial(**dict(opts, mesh=48)).signature_key != live.signature_key


def test_periodic_torque_archive_validates_the_selected_id_chart():
    sim = _particles()
    opts = {"sources": "all", "method": "ewald", "box_size": 16, "id_field": "iord", "check": 3, "threads": 1}
    parent = GravitationalTorque(**opts)(sim)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(parent))
    with pytest.raises(ValueError, match="compact"):
        VirialResult.from_torque(saved)
    with pytest.raises(ValueError, match="compact"):
        TensorVirial(**opts)(sim)
    subset = VirialResult.from_torque(saved, ids=sim.star["iord"][::-1])
    live = TensorVirial(**opts, target="star")(sim)
    shifted = TensorVirial(**opts, target="star", center=(0.1, 0.5, 0.0))(sim)
    np.testing.assert_allclose(subset.W, live.W, rtol=1e-12)
    np.testing.assert_allclose(shifted.W, live.W, rtol=1e-12)
    np.testing.assert_array_equal(subset.gravity.check_indices, parent.check_indices)
    assert subset.gravity.parent_count == len(sim)
    assert subset.gravity.solver_info["all"]["method"] == "ewald"
    # The same noncompact source selection is invalid for a minimum-image chart.
    with pytest.raises(ValueError, match="compact"):
        TensorVirial(**dict(opts, method="direct"), target="star")(sim)


@pytest.mark.parametrize("cls", [TensorVirial, GasVirial])
def test_virial_recipe_identity_distinguishes_pre_solver_keys(cls):
    with pytest.raises(ValueError, match="signature version 0 differs from current 2"):
        CalculatorBase.from_key(f'pe1:{{"@properties.{cls.__name__}":{{}}}}')
    node = cls(method="fmm")
    assert CalculatorBase.from_key(node.signature_key).signature_key == node.signature_key
    assert node.signature_key != cls().signature_key


def test_legacy_torque_and_fixed_gas_volume():
    sim = _particles()
    opts = {"method": "fmm", "multipole_order": 5, "theta": 0, "threads": 1, "target": "gas"}
    result = GasVirial(**opts, magnetized=False)(sim).particles
    assert result.gravity.boundary == "isolated"
    assert result.gravity.solver_info["gas"]["multipole_order"] == 5
    direct = TensorVirial(target="gas", method="direct", frame="inertial")(sim)
    np.testing.assert_allclose(result.W, direct.W, rtol=1e-12)
    archive = GravitationalTorque(target="gas", method="direct", id_field="iord")(sim)
    for key in ("boundary", "check_method", "solver_info"):
        archive.pop(key)
    old = VirialResult.from_torque(archive, frame="inertial")
    assert "solver_info" not in old.gravity
    np.testing.assert_array_equal(old.W, direct.W)
    with pytest.raises(ValueError, match="Unwrap"):
        GasVirial(method="treepm", box_size=16)
    with pytest.raises(ValueError, match="box_size"):
        TensorVirial(method="treepm")
    with pytest.raises(ValueError, match="multipole_order"):
        TensorVirial(method="fmm", multipole_order=1)
