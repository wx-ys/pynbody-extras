"""Independent pair laws, torque reuse, source coverage and shared grid measurements."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

require_native()

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import (
    GravitationalTorque,
    InertiaTensor,
    SelfBinding,
    TensorVirial,
    VirialFromTorque,
    VirialResult,
    fit_adaptive_potential,
    fit_potential,
    virial_history,
)

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")


def particles(n=12):
    s = pynbody.new(dm=n, star=n, order="dm,star")
    rng = np.random.default_rng(381)
    s["pos"] = SimArray(rng.normal(size=(len(s), 3)), "kpc")
    s["vel"] = SimArray(rng.normal(size=(len(s), 3)), "km s^-1")
    s["mass"] = SimArray(rng.uniform(1e5, 8e5, len(s)), "Msol")
    s["iord"] = np.arange(len(s), dtype=np.uint64) + np.uint64(2**63 + 99)
    return s


@pytest.mark.parametrize("eps", [0, 1.5])
def test_pair_law_and_distinction_from_energy(eps):
    s = particles(1)
    s["pos"][:] = [[0.0, 2.0, 0.0], [3.0, -2.0, 0.0]]
    s["mass"][:] = [2, 5]
    r = TensorVirial("all", method="direct", softening=eps)(s)
    energy = SelfBinding(method="direct", softening=eps)(s)
    delta = np.array([3.0, -4.0, 0])
    expected = -10 * G * np.outer(delta, delta) / (25 + eps**2) ** 1.5
    np.testing.assert_allclose(r.W_total, expected)
    ratio = float(r.traces.W_total) / float(energy["potential"])
    assert ratio == pytest.approx(25 / (25 + eps**2))
    if eps:
        assert ratio < 1
    inertial = TensorVirial(method="direct", frame="inertial", softening=eps)(s)
    np.testing.assert_allclose(InertiaTensor()(s), np.eye(3) * float(inertial.traces.I) - np.asarray(inertial.I))


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("kernel", ["spline", "plummer"])
def test_same_force_on_all_paths_and_portable_replay(method, kernel):
    sim = particles(26)
    before = sim["pos"].copy()
    options = {
        "sources": {"stars": FamilyFilter("star"), "halo": "dm"},
        "target": FamilyFilter("star") & Sphere("1.8 kpc"),
        "method": method,
        "kernel": kernel,
        "softening": {"dm": "300 pc", "star": 0.1},
        "check": 5,
        "id_field": "iord",
        "axis": (2, 3, 0),
        "center": (0.2, -1.0, 0.0),
    }
    node = GravitationalTorque(**options)
    spin = {"frame": "rotating", "omega": (0, 0, 2), "frame_velocity": (4, -2, 1)}
    live = TensorVirial(**options, **spin)
    assert live.signature_key != TensorVirial(**options).signature_key
    recipe = Pipeline({"raw": node, "post": VirialFromTorque(**spin, source=node), "live": live})
    rebuilt = CalculatorBase.from_key(recipe.signature_key)
    original = recipe(sim)
    codec = ValueCodec(portable_only=True)
    values = codec.decode(codec.encode(rebuilt(sim)))
    a, b = values["live"], values["post"]
    assert isinstance(a, VirialResult) and isinstance(b, VirialResult)
    assert a.sources == b.sources == ("stars", "halo")
    assert a.count == b.count == len(values["raw"].indices)
    assert a.gravity.uncovered_sources == 0 and a.count < len(sim.star)
    assert a.gravity.overlap.tolist() == [a.count, 0]
    assert a.gravity.errors["halo"].acceleration.absolute.shape == (5,)
    np.testing.assert_array_equal(a.ids, values["raw"].ids)
    np.testing.assert_array_equal(a.particle_mass, values["raw"].mass)
    for key in ("I", "I_dot", "K", "W", "residual", "source_acceleration"):
        np.testing.assert_allclose(a[key], b[key])
        np.testing.assert_allclose(a[key], original["live"][key])
    np.testing.assert_allclose(a.projected.W, a.axis @ np.asarray(a.W) @ a.axis)
    np.testing.assert_allclose(sim["pos"], before)


@pytest.mark.parametrize("eps", [0.0, 0.65])
def test_external_point_mass_converges_to_the_analytic_tidal_field(eps):
    """COM subtraction leaves the linear tide with O(R²) relative curvature error."""
    s = pynbody.new(dm=1, star=2, order="dm,star")
    d = np.array([10.0, 4.0, -3.0])
    direction = np.array([1.0, 0.2, -0.1])
    s["mass"] = SimArray([1e9, 2.0, 2.0], "Msol")
    s["vel"] = SimArray(np.zeros((3, 3)), "km s^-1")
    size2 = d @ d + eps**2
    tide = G * 1e9 * (3 * np.outer(d, d) - size2 * np.eye(3)) / size2**2.5
    op = TensorVirial({"companion": "dm"}, target="star", method="direct", softening=eps)
    errors = []
    for radius in (1.0, 0.5, 0.25, 0.125):
        r = direction * radius
        s["pos"] = SimArray([d, r, -r], "kpc")
        measured = op(s)
        directed = 4.0 * np.outer(r, tide @ r)
        linear = 0.5 * (directed + directed.T)
        assert measured.sources == ("companion",) and measured.gravity.overlap[0] == 0
        errors.append(np.linalg.norm(np.asarray(measured.W[0]) - linear) / np.linalg.norm(linear))
    np.testing.assert_allclose(np.divide(errors[1:], errors[:-1]), 0.25, rtol=0.025)
    assert errors[-1] < 5e-4


def test_target_and_source_apertures_differ():
    s = particles()
    all_sources = TensorVirial(target="star", method="direct")(s)
    stars = TensorVirial(method="direct")(s.star)
    assert stars.sources == ("star",)
    np.testing.assert_allclose(all_sources.W[all_sources.sources.index("star")], stars.W_total)
    assert not np.allclose(all_sources.W_total, stars.W_total)
    short = TensorVirial(["dm"], target="star", method="direct")(s)
    assert short.gravity.uncovered_sources == len(s.star)
    np.testing.assert_allclose(short.W_total + stars.W_total, all_sources.W_total)
    assert all_sources.ids is None and all_sources.particle_mass is None


def test_membership_failures_and_missing_velocity():
    s = particles()
    with pytest.raises(ValueError, match="overlap"):
        TensorVirial({"all": "all", "extra": "star"})(s)
    mixed = GravitationalTorque({"all": "all", "extra": "star"}, allow_overlap=True, id_field="iord")(s)
    with pytest.raises(ValueError, match="Overlapping"):
        VirialResult.from_torque(mixed, independent_sources=True)
    with pytest.raises(ValueError, match="velocity"):
        VirialResult.from_torque(GravitationalTorque()(s))
    with pytest.raises(ValueError, match="mass"):
        TensorVirial(target="gas")(s)
    with pytest.raises(ValueError, match="unique interaction"):
        TensorVirial()(s[[0, 0, 1]])
    with pytest.raises(ValueError, match="compact"):
        TensorVirial(method="direct", box_size=4)(s)
    s["iord"][0] = s["iord"][1]
    with pytest.raises(ValueError, match="unique"):
        TensorVirial(id_field="iord")(s)
    del s["vel"]
    with pytest.raises((KeyError, ValueError), match="vel"):
        TensorVirial()(s)


def test_grid_subsets_add_in_a_shared_observer_without_local_gravity():
    s = particles(60)
    raw = GravitationalTorque(target="star", method="direct", id_field="iord")(s)
    entire = VirialResult.from_torque(raw, frame="inertial")
    bins = Bin1D("r", edges=[0, 1, 2, 7])(s.star)
    pieces = [VirialResult.from_torque(raw, frame="inertial", ids=bins.particles_at_bin[k]["iord"]) for k in range(3)]
    np.testing.assert_allclose([float(p.mass) for p in pieces], bins["mass.sum"])
    for key in ("I", "I_dot", "K", "W", "residual"):
        np.testing.assert_allclose(sum(np.asarray(p[key]) for p in pieces), entire[key], atol=1e-7)
    with pytest.raises(ValueError, match="present"):
        VirialResult.from_torque(raw, ids=[1])
    with pytest.raises(ValueError, match="unique"):
        VirialResult.from_torque(raw, ids=[int(raw.ids[0])] * 2)


def test_shared_torque_pipeline_adds_components_only_with_a_common_observer():
    s = particles(15)
    forces = GravitationalTorque(id_field="iord", method="direct", center=[1.0, 2.0, 3.0])
    settings = {"source": forces, "frame": "inertial", "frame_velocity": [1.0, 2.0, 1.0]}
    ids = s.star["iord"].copy()[::-1]
    stars = VirialFromTorque(ids=ids, **settings)
    halo = VirialFromTorque(ids=s.dm["iord"], **settings)
    shared = Pipeline({"disc": stars, "halo": halo, "all": VirialFromTorque(**settings)})
    ids[:] = 0
    values = CalculatorBase.from_key(shared.signature_key)(s)
    np.testing.assert_array_equal(values["disc"].ids, s.star["iord"][::-1])
    for key in ("I", "I_dot", "K", "W", "residual"):
        np.testing.assert_allclose(values["disc"][key] + values["halo"][key], values["all"][key], rtol=1e-11)
    with pytest.raises(ValueError, match="unique"):
        VirialFromTorque(ids=[1, 1], **settings)


def test_component_offsets_and_torque_recover_the_full_force_moment():
    sim = particles()
    raw = GravitationalTorque(target="star", method="direct", id_field="iord", center=(1, 2, -1))(sim)
    common = VirialResult.from_torque(raw, frame="inertial", frame_velocity=(4, -2, 1))
    local = VirialResult.from_torque(raw)
    d = np.asarray(local.center - common.center)
    u = np.asarray(local.frame_velocity - common.frame_velocity)
    mass = float(local.mass)
    for key, correction in (
        ("I", np.outer(d, d)),
        ("I_dot", np.outer(d, u) + np.outer(u, d)),
        ("K", 0.5 * np.outer(u, u)),
    ):
        np.testing.assert_allclose(np.asarray(local[key]) + mass * correction, common[key])

    for i, a in enumerate(np.asarray(local.source_acceleration)):
        offset = 0.5 * mass * (np.outer(d, a) + np.outer(a, d))
        np.testing.assert_allclose(np.asarray(local.W[i]) + offset, common.W[i])
        x, y, z = np.asarray(raw.total[i])
        antisymmetric = 0.5 * np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
        complete = (np.asarray(raw.position).T * np.asarray(raw.mass)) @ np.asarray(raw.acceleration[i])
        np.testing.assert_allclose(np.asarray(common.W[i]) + antisymmetric, complete, atol=1e-7)


def test_family_only_target_velocities_and_missing_target():
    s = particles()
    expected = TensorVirial(target="star", method="direct", id_field="iord")(s)
    stored = s.star["vel"].copy()
    del s["vel"]
    s.star["vel"] = stored
    raw = GravitationalTorque(target="star", method="direct", id_field="iord")(s)
    np.testing.assert_allclose(VirialResult.from_torque(raw).residual, expected.residual)
    np.testing.assert_allclose(TensorVirial(target="star", method="direct")(s).K, expected.K)
    with pytest.raises(ValueError, match="vel"):
        TensorVirial(target="dm")(s)


def test_active_transform_requires_history_basis_and_archived_velocities_align():
    s = particles()
    op = TensorVirial(id_field="iord", method="direct")
    original = op(s)
    axes = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    with s.rotate(axes):
        rotated = op(s)
        raw = GravitationalTorque(id_field="iord", method="direct")(s)
        copy = VirialResult.from_torque(raw)
        assert rotated.gravity.transformed and copy.gravity.transformed
    history = {0: original, 1: rotated, 2: copy}
    times = {0: 0.0, 1: 1.0, 2: 2.0}
    with pytest.raises(ValueError, match="explicit basis"):
        virial_history(history, times)
    corrected = virial_history(history, times, basis=np.stack([np.eye(3), axes, axes]))
    np.testing.assert_allclose(corrected.I[0], corrected.I[1])
    np.testing.assert_allclose(corrected.W[0], corrected.W[2])
    raw["velocity"] = raw.velocity[:-1]
    with pytest.raises(ValueError, match="velocity"):
        VirialResult.from_torque(raw, ids=raw.ids[:2])


def test_adaptive_source_replay_coverage_and_local_tide():
    sim = particles(3)
    sim.star["pos"][:] = [[1.499, 0, 0], [1.501, 0, 0], [3, 0, 0]]
    model = fit_adaptive_potential(
        [[0, 0, 0]],
        [1e9],
        targets=[[0, 0, 0], [2, 0, 0], [0, 0, 1]],
        softening=0.4,
        candidates={"kind": "central_mass"},
        limits={"force": 1e-9},
    )
    options = {"sources": {"core": model}, "target": "star", "center": [2, 1, 0], "id_field": "iord"}
    recipe = TensorVirial(**options)
    live = CalculatorBase.from_key(recipe.signature_key)(sim)
    check = live.gravity.potential_quality["core"]
    assert check["passed"] and check["field_id"] == model.quality["field_id"]
    assert check == recipe(sim).gravity.potential_quality["core"]
    assert check["in_sample_count"] == 2
    assert float(check["in_sample_mass"]) == pytest.approx(float(sim.star["mass"][:2].sum()))
    assert "in_sample_bounds" not in live.gravity

    raw = GravitationalTorque(**options)(sim)
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(codec.encode(raw))
    np.testing.assert_array_equal(restored.in_sample_bounds["core"], [True, True, False])
    np.testing.assert_allclose(VirialResult.from_torque(restored).W, live.W)
    subset = VirialResult.from_torque(restored, ids=raw.ids[1::-1])
    assert subset.gravity.potential_quality["core"]["in_sample_count"] == subset.count == 2
    assert subset.gravity.potential_quality["core"]["in_sample_mass"] == pytest.approx(float(subset.mass))
    outside = VirialResult.from_torque(restored, ids=raw.ids[2:])
    assert outside.gravity.potential_quality["core"]["in_sample_count"] == 0
    tide = np.asarray(model.tidal_tensor(subset.center, step=1e-4))
    linear = np.asarray(subset.I) @ tide.T
    np.testing.assert_allclose(subset.W_total, (linear + linear.T) / 2, rtol=0.002, atol=1e-7)

    model.components[0]["coefficients"][0, 0] *= 2
    with pytest.raises(ValueError, match="stale"):
        TensorVirial(**options)(sim)


def test_repeated_fitted_component_cannot_be_counted_twice():
    s = particles()
    halo = fit_potential(s.dm, nmax=2, lmax=2, scale_radius=1.0)
    stars = fit_potential(s.star, nmax=2, lmax=2, scale_radius=1.0)
    kwargs = {"target": "star", "sources": {"halo": halo, "combined": halo + stars}, "id_field": "iord"}
    with pytest.raises(ValueError, match="double count"):
        TensorVirial(**kwargs, independent_sources=True)(s)
    saved = GravitationalTorque(**kwargs)(s)
    with pytest.raises(ValueError, match="double count"):
        VirialResult.from_torque(saved, independent_sources=True)


def test_external_and_particle_sources_require_an_explicit_partition():
    s = particles()
    halo = fit_potential(s.dm, nmax=3, lmax=2, scale_radius=1.0)
    options = {"sources": {"halo": halo, "disc": "star"}, "target": "star", "method": "direct"}
    with pytest.raises(ValueError, match="independent_sources"):
        TensorVirial(**options)(s)
    mixed = TensorVirial(**options, independent_sources=True)(s)
    r = np.asarray(s.star["pos"]) - np.asarray(mixed.center)
    directed = r.T @ (np.asarray(s.star["mass"])[:, None] * np.asarray(halo.acceleration(s.star["pos"])))
    np.testing.assert_allclose(mixed.W[0], (directed + directed.T) / 2)
    assert mixed.gravity.uncovered_sources is None
    assert mixed.gravity.independent_sources
    assert mixed.gravity.smooth == (True, False)
