"""Force-model torques, portable recipes and detached timelines without particle gravity."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_branch_study import branch

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import (
    AngularMomentumBudget,
    GravitationalTorque,
    PotentialExpansion,
    TorqueMap,
    TorqueMatrix,
    TorqueProfile,
    TorqueResult,
    angular_momentum_budget,
    fit_potential,
)
from pynbodyext.transforms import ShiftPosTo


def snapshot():
    rng = np.random.default_rng(4825)
    s = pynbody.new(dm=17, star=4, order="dm,star")
    s["pos"] = SimArray(rng.normal(size=(21, 3)), "kpc")
    s["vel"] = SimArray(rng.normal(size=(21, 3)), "km s^-1")
    s["mass"] = SimArray(rng.uniform(1e5, 1e6, 21), "Msol")
    s["iord"] = np.arange(21, dtype=np.uint64) + np.uint64(2**63 + 9)
    return s


def test_smooth_field_matches_azimuthal_derivative_about_offset_origin():
    sim = snapshot()
    origin = np.array([0.6, -0.4, 0.9])
    model = fit_potential(sim.dm, scale_radius=0.8, nmax=5, lmax=4)
    result = GravitationalTorque({"halo": model}, target="star", center=origin, check=2)(sim)
    assert result.smooth == (True,) and result.overlap.tolist() == [-1]
    assert not result.errors and result.uncovered_sources is None
    np.testing.assert_allclose(result.source_mass, [sim.dm["mass"].sum()])

    def phi(angle):
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return np.asarray(model.potential(np.asarray(result.position) @ rot.T + origin))

    step = 1e-5
    dphi = (phi(step) - phi(-step)) / (2 * step)
    np.testing.assert_allclose(result.specific_projected[0], -dphi, rtol=2e-8, atol=1e-9)
    matrix = TorqueMatrix({"halo": model}, targets=["star"], center=origin)(sim)
    np.testing.assert_allclose(matrix.torque[0], result.total)
    assert not matrix.complete and not matrix.conservation_expected and matrix.defect is None
    with pytest.raises(ValueError, match="targets"):
        TorqueMatrix({"halo": model})(sim)
    with pytest.raises(ValueError, match="box_size"):
        GravitationalTorque({"halo": model}, box_size=100)(sim)


def test_axisymmetric_and_composite_fields_keep_their_own_gravity():
    sim = snapshot()
    spherical = fit_potential(sim.dm, nmax=4, lmax=0)
    disc = fit_potential(sim.star, symmetry="axisymmetric", lmax=4, nmax=3)
    fields = GravitationalTorque({"spherical": spherical, "disc": disc})(sim)
    np.testing.assert_allclose(fields.specific[0], 0, atol=1e-12)
    np.testing.assert_allclose(fields.specific_projected[1], 0, atol=1e-12)
    total = GravitationalTorque({"sum": spherical + disc}, softening="3 kpc")(sim)
    np.testing.assert_allclose(total.acceleration[0], fields.acceleration.sum(axis=0))
    assert np.max(np.abs(fields.specific[1])) > 1e-5


def test_nested_models_filters_transforms_storage_and_replay():
    sim = snapshot()
    before = sim["pos"].copy()
    src = {
        "halo": PotentialExpansion(nmax=4, lmax=4).filter(FamilyFilter("dm")),
        "disc": PotentialExpansion(nmax=3, lmax=2).filter(FamilyFilter("star")),
    }
    node = GravitationalTorque(src, target=FamilyFilter("star") & Sphere(10), id_field="iord")
    assert (
        node.signature_key
        != GravitationalTorque(dict(reversed(src.items())), target=node.target, id_field="iord").signature_key
    )
    shift = ShiftPosTo(np.array([0.5, 0.75, 0.9]))
    with pytest.raises(ValueError, match="transforms"):
        GravitationalTorque({"halo": src["halo"].transform(shift)})
    op = Pipeline(
        {
            "vectors": node,
            "profile": TorqueProfile([0, 5, 10], source=node),
            "image": TorqueMap([-10, 10], [-10, 0, 10], source=node),
        }
    ).transform(shift)
    rebuilt = CalculatorBase.from_key(op.signature_key)
    store = InMemoryResultStore()
    first = op.run(sim, store=store)
    replay = rebuilt.run(sim, store=store)
    assert replay.from_store and replay.store_ref == first.store_ref
    value = replay.value["vectors"]
    assert isinstance(value, TorqueResult)
    assert value.sources == ("halo", "disc")
    np.testing.assert_array_equal(value.ids, sim.star["iord"])
    np.testing.assert_allclose(value.total, replay.value["profile"].torque.sum(axis=1))
    np.testing.assert_allclose(value.total, replay.value["image"].torque.sum(axis=(1, 2)))
    np.testing.assert_allclose(sim["pos"], before)
    fresh = rebuilt(sim)["vectors"]
    np.testing.assert_allclose(fresh.total, value.total)
    # Distinct sibling selectors must evaluate on different families.
    np.testing.assert_allclose(value.source_mass, [sim.dm["mass"].sum(), sim.star["mass"].sum()])


def test_timeline_receipts_and_gap_reasons_survive_portable_budget(tmp_path):
    def loader(path):
        sim = pynbody.load(path)
        # The fixture writes only mass, position and velocity. Supply the two
        # unused columns before lazy loading the packed particle records.
        sim["eps"] = SimArray(np.zeros(len(sim)), "kpc")
        sim["phi"] = SimArray(np.zeros(len(sim)), "km^2 s^-2")
        sim["iord"] = np.arange(len(sim), dtype=np.uint64) + np.uint64(2**63)
        return sim

    sample = GravitationalTorque({"model": PotentialExpansion(nmax=0, lmax=0, scale_radius=1.0)}, id_field="iord")
    with Database(tmp_path / "results.sqlite") as db:
        tree = branch(db, tmp_path)
        db.bind_loader("default", loader)
        table = tree.study(calculations={"field": sample}).run()
        ref = table.timeline.cell((93, 8), "field").ref
        table.save(tmp_path / "field.json")
    restored = StudyTable.load(tmp_path / "field.json")
    budget = angular_momentum_budget(restored, (0, 4, 8, 9, 20), label="field")
    codec = ValueCodec(portable_only=True)
    output = codec.decode(codec.encode(budget))
    assert isinstance(output, AngularMomentumBudget)
    assert output.snapshots == (93, 95, 96, 97, 99)
    assert output.reasons == (None, "unknown_membership", "unregistered_subhalo", "unbound_catalogue", None)
    assert not output.valid.any() and np.isnan(output.residual).all()
    assert ref is not None and output.receipts[0] == ref.as_dict()
    assert output.ids == (2**63, 2**63 + 1)
    assert output.gravity_samples[0]["smooth"] == (True,)
    assert output.gravity_samples[1] is None
