"""Live family selections, graph sharing, cold replay and pinned study observations."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue
from stellar_helpers import field, tracers

import pynbodyext as pe
from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, CalculatorBase, InMemoryResultStore, Pipeline, ValueCodec
from pynbodyext.filters import StellarComponent
from pynbodyext.transforms import AlignVec, ShiftPosTo, ShiftVelTo


def galaxy():
    stars = tracers([0.92, 0.83, 0.51, -0.93, 0.24, 0.88, 0.77, 0.89], [1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0])
    s = pynbody.new(gas=3, dm=4, star=8)
    for key in ("pos", "vel", "mass"):
        s[key].units = stars[key].units
        s.star[key][:] = stars[key]
    # An integer on another family must never select a star by accident.
    s["iord"] = np.concatenate((stars["iord"][:7], stars["iord"]))
    s.star["age"] = SimArray(np.arange(8.0) + 0.2, "Gyr")
    s.star["metals"] = SimArray(np.arange(8.0) * 0.002, "1")
    return s


def test_live_view_family_fields_and_alignment_without_mutation():
    s = galaxy()
    plan = p.StellarDecomposition("circularity", source=p.StellarKinematics(field(), axis=(0.0, 0.0, 1.0), aperture=2))
    result = plan(s)
    before = set(s.keys())
    selected = result.select(s, "disk")
    np.testing.assert_array_equal(selected["iord"], s.star["iord"][:2])
    np.testing.assert_array_equal(selected["age"], [0.2, 1.2])
    assert result.particle_array(s).tolist() == [-2] * 7 + [1, 1, 0, 2] + [-2] * 4
    reverse = s.star[[5, 3, 1, 0]]
    assert result.particle_array(reverse).tolist() == [-2, 2, 1, 1]
    assert result.particle_array(s.star[[0, 0, 2]]).tolist() == [1, 1, 0]
    np.testing.assert_allclose(result.particle_array(reverse, "disk"), [np.nan, 0.0, 1.0, 1.0], equal_nan=True)
    np.testing.assert_array_equal(result.mask(reverse, "disk", probability=0.75), [False, False, True, True])
    assert set(s.keys()) == before
    with pytest.raises(ValueError, match="component"):
        result.select(s, "bar")
    with pytest.raises(ValueError, match="probability"):
        result.mask(s, "disk", probability=0.0)


def test_whole_pipeline_transform_keeps_field_axis_and_stellar_targets_together():
    from pynbodyext.filters import FamilyFilter

    s = galaxy()
    center, bulk = np.array([100.0, 30.0, -6.0]), np.array([-20.0, 105.0, 3.0])
    s["pos"][:] = np.roll(np.asarray(s["pos"]), 1, axis=1) + center
    s["vel"][:] = np.roll(np.asarray(s["vel"]), 1, axis=1) + bulk
    # Give the entire source a spherical component at the chart origin.
    s.dm["mass"][:] = 2.5e10
    s.gas["mass"][:] = 1e8
    start = [np.asarray(s[key]).copy() for key in ("pos", "vel")]
    spin = p.AngMomVec().filter(FamilyFilter("star"))
    model = p.PotentialExpansion(2.0, nmax=0, lmax=0)
    calc = p.StellarKinematics(model, axis=spin)
    graph = (
        Pipeline({"stars": calc, "field": model})
        .transform(ShiftPosTo(center))
        .transform(ShiftVelTo(bulk))
        .transform(AlignVec(np.array([1.0, 0.0, 0.0])))
    )
    out = CalculatorBase.from_key(graph.signature_key)(s)
    f = out["stars"]
    np.testing.assert_allclose(f.axis, [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(f.position[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(f.phi, out["field"].evaluate(f.position)[0])
    for key, expected in zip(("pos", "vel"), start, strict=True):
        np.testing.assert_allclose(s[key], expected, atol=1e-12)
    with pytest.raises(ValueError, match="transforms"):
        p.StellarKinematics(model, axis=spin.transform(AlignVec(np.array([1.0, 0.0, 0.0]))))
    with pytest.raises(ValueError, match="Centre"):
        p.StellarKinematics(model, center=center)(s)


def test_empty_or_invalid_mass_view_is_rejected_before_computing_a_field(monkeypatch):
    from pynbodyext.extensions.properties import potential

    monkeypatch.setattr(potential, "fit_potential", lambda *args, **kwargs: pytest.fail("unexpected stellar-only fit"))
    calc = p.StellarKinematics(p.PotentialExpansion())
    with pytest.raises(ValueError, match="full mass"):
        calc(galaxy().star)
    with pytest.raises(ValueError, match="positive nonstellar"):
        calc(galaxy())


def test_component_science_pipeline_evaluates_the_shared_field_once(monkeypatch):
    s = galaxy()
    from pynbodyext.extensions.properties import stellar

    calls = []
    measure = stellar.measure

    def observed(*args, **kwargs):
        calls.append(1)
        return measure(*args, **kwargs)

    monkeypatch.setattr(stellar, "measure", observed)
    kin = p.StellarKinematics(field(), axis=(0.0, 0.0, 1.0))
    plan = p.StellarDecomposition("circularity", source=kin)
    cut = StellarComponent("disk", source=plan)
    bins = Bin1D("rxy", edges=[0, 2, 4])
    graph = Pipeline(
        {
            "members": plan,
            "mass": p.ParamSum("mass").filter(cut),
            "density": p.VolumeDensity("4 kpc").filter(cut),
            "shape": p.InertiaTensor().filter(cut),
            "velocity": p.AngMomVec().filter(cut),
            "spin": p.SpinProfile([0, 0, 1], component=cut, bins=bins),
            "modes": p.FourierModes(bins, modes=(2,), pattern_speed=False).filter(cut),
            "ages": p.ParamSum("age").filter(cut),
            "metals": p.ParamSum("metals").filter(cut),
        }
    )
    replay = CalculatorBase.from_key(graph.signature_key)
    assert replay.signature_key == graph.signature_key
    store = InMemoryResultStore(codec=ValueCodec(portable_only=True))
    receipt = replay.run(s, store=store)
    out = store.fetch(receipt.store_ref).value
    assert len(calls) == 1
    stars = out["members"].select(s, "disk")
    assert len(stars) == 5
    assert out["mass"] == pytest.approx(10.0)
    assert out["density"] == pytest.approx(10 / (4 * np.pi * 64 / 3))
    np.testing.assert_allclose(out["shape"], p.InertiaTensor()(stars))
    np.testing.assert_allclose(out["velocity"], p.AngMomVec()(stars))
    np.testing.assert_allclose(out["spin"]["angle_deg"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(out["spin"]["retrograde_fraction"], [0.0, 0.0])
    np.testing.assert_allclose(out["modes"]["mass"], [4.0, 6.0])
    assert out["ages"] == pytest.approx(sum(stars["age"].view(np.ndarray)))
    assert out["metals"] == pytest.approx(sum(stars["metals"].view(np.ndarray)))
    profiles = bins(stars)
    np.testing.assert_allclose(np.asarray(profiles["age.mean@mass"]), [0.7, 6.2])
    np.testing.assert_allclose(np.asarray(profiles["metals.mean@mass"]), [0.001, 0.012])


def test_recipe_hash_weight_probability_and_cold_process_replay():
    s = galaxy()
    k = p.StellarKinematics(field(), axis=(0, 0, 1))
    plan = p.StellarDecomposition(source=k, n_components=2, weight="mass", model_options={"counter_cut": -0.6})
    assert plan.signature_key != p.StellarDecomposition(source=k, n_components=2, weight="mass").signature_key
    assert callable(plan.options)
    c = plan(s)
    codec = ValueCodec(portable_only=True)
    data = json.dumps([plan.signature_key, codec.encode(c)])
    code = """
import json,sys
import numpy as np
from pynbodyext.calculate import ValueCodec, CalculatorBase
key,payload=json.load(sys.stdin)
c=ValueCodec(portable_only=True).decode(payload)
assert type(c).__name__=="StellarComponents"
assert type(c.features).__name__=="StellarFeatures"
assert not any(m.startswith("pynbodyext.extensions.properties.") for m in sys.modules)
d=c.features.decompose(n_components=2,weight="mass",counter_cut=-.6)
np.testing.assert_allclose(c.probabilities,d.probabilities)
np.testing.assert_array_equal(c.labels,d.labels)
assert CalculatorBase.from_key(key).signature_key==key
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], input=data, text=True, check=True)
    mask = StellarComponent("cold_disk", probability=0.5, source=plan)
    np.testing.assert_array_equal(mask(s), c.mask(s, "cold_disk", probability=0.5))


def test_branch_study_keeps_integer_ids_membership_and_receipts_after_export(tmp_path):
    path = tmp_path / "branch.sqlite"
    export = tmp_path / "components.json"
    with pe.Database(path) as db:
        inputs = {}
        catalogues = {}
        for snap in (8, 9):
            sim = galaxy()
            sim._filename = str(tmp_path / f"snapshot_{snap}")
            sim["grp"] = np.zeros(len(sim), dtype=int)
            inputs[Path(sim.filename).name] = sim
            obj = db.register(sim, simulation="galaxy", snapshot=str(snap), loader="stellar")
            cat = db.register_catalogue(obj, HaloNumberCatalogue(sim, array="grp"), name="groups", revision="A")
            cat.halos[0].subhalos.register(1, particles=sim[:])
            catalogues[snap] = cat
        db.bind_loader("stellar", lambda filename: inputs[Path(filename).name])
        tree = db.import_sublink(
            {
                "SubhaloID": [90, 80],
                "SnapNum": [9, 8],
                "SubfindID": [1, 1],
                "FirstProgenitorID": [80, -1],
                "DescendantID": [-1, 90],
            },
            name="track",
            revision="A",
            root=(9, 1),
            catalogues=catalogues,
        )
        plan = p.StellarDecomposition("circularity", source=p.StellarKinematics(field(), axis=(0, 0, 1)))
        study = tree.study(calculations={"parts": plan})
        table = study.run()
        table.save(export)
        assert all(step.action == "reuse" for step in study.plan())
    offline = pe.StudyTable.load(export)
    h = p.component_history(offline, "parts", times_gyr={8: 8.0, 9: 9.0})
    assert h.snapshots == (8, 9)
    assert all(ref is not None for ref in h.refs)
    assert h.refs[0].record_ref == table.timeline.cell((8, 1), "parts").ref.record_ref
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(json.loads(json.dumps(codec.encode(h))))
    assert isinstance(saved, p.ComponentHistory) and saved.refs == h.refs
    assert isinstance(saved.intervals[0], p.ComponentTransition)
    np.testing.assert_array_equal(saved.intervals[0].ids_for("stable"), h.intervals[0].shared_ids)
    np.testing.assert_allclose(h.mass, [[4.0, 10.0, 2.0, 0.0]] * 2)
    step = h.intervals[0]
    assert len(step.ids_for("stable")) == 8
    assert step.shared_ids[0] == 2**63 + 5
    history = p.radial_migration(offline, "parts", times_gyr={8: 8, 9: 9}, edges=[0, 3, 10], symmetrize=True)
    replay = codec.decode(json.loads(json.dumps(codec.encode(history))))
    assert isinstance(replay, p.RadialMigration) and replay.refs == h.refs
    np.testing.assert_array_equal(replay.intervals[0].shared_ids, step.shared_ids)
    np.testing.assert_allclose(replay.intervals[0].delta("lz"), 0)
    with pe.Database(path, read_only=True) as db:
        db.bind_loader("stellar", lambda _: pytest.fail("unexpected particle IO"))
        again = db.tree("track", revision="A").study(calculations={"parts": plan}).collect()
        np.testing.assert_allclose(p.component_history(again, "parts", times_gyr={8: 8.0, 9: 9.0}).mass, h.mass)
