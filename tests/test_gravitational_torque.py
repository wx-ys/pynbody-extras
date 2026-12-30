"""Independent signed torque, membership, units and exchange controls."""

import inspect

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

require_native()

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import GravitationalTorque, TorqueMap, TorqueMatrix, TorqueProfile

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")
TORQUE = "Msol km^2 s^-2"


@pytest.mark.parametrize(
    "cls, receivers", [(GravitationalTorque, ("target", "id_field")), (TorqueMatrix, ("targets",))]
)
def test_public_torque_signature_and_recipe_order(cls, receivers):
    params = inspect.signature(cls).parameters
    assert tuple(params) == (
        "sources",
        *receivers,
        "center",
        "axis",
        "softening",
        "kernel",
        "method",
        "theta",
        "leaf_capacity",
        "multipole_order",
        "box_size",
        "mesh",
        "assignment",
        "interlace",
        "split_scale",
        "threads",
        "allow_overlap",
        "check",
    )
    assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for k, p in params.items() if k != "sources")
    legacy = f'pe1:{{"@properties.{cls.__name__}":{{}}}}'
    with pytest.raises(ValueError, match="signature version 0 differs from current 2"):
        CalculatorBase.from_key(legacy)
    key = f'pe1:{{"class":"pynbodyext.properties.{cls.__name__}","node":"dataclass","version":2}}'
    assert cls().signature_key == key
    assert CalculatorBase.from_key(key).signature_key == key


def pair():
    s = pynbody.new(dm=1, star=1, order="dm,star")
    s["pos"] = SimArray([[1.0, 0, 0], [0.0, 2, 0]], "kpc")
    s["mass"] = SimArray([3.0, 7.0], "Msol")
    s["vel"] = SimArray([[0.0, 2, 0], [-1.0, 0, 0]], "km s^-1")
    s["iord"] = np.array([2**63 + 1, 42], dtype="uint64")
    return s


def test_signed_specific_total_and_target_identity():
    sim = pair()
    node = GravitationalTorque(
        {"disc": FamilyFilter("star")},
        target=Sphere("1.5 kpc"),
        softening="500 pc",
        axis=(0, 0, -2),
        method="direct",
        id_field="iord",
    )
    replay = CalculatorBase.from_key(node.signature_key)
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(replay(sim)))
    factor = G * 7 / 5.25**1.5
    assert data.ids.tolist() == [2**63 + 1]
    np.testing.assert_allclose(data.acceleration.in_units("km^2 s^-2 kpc^-1"), [[[-factor, 2 * factor, 0]]])
    np.testing.assert_allclose(data.specific.in_units("km^2 s^-2"), [[[0, 0, 2 * factor]]])
    np.testing.assert_allclose(data.torque.in_units(TORQUE), [[[0, 0, 6 * factor]]])
    np.testing.assert_allclose(data.total.in_units(TORQUE), [[0, 0, 6 * factor]])
    np.testing.assert_allclose(data.projected.in_units(TORQUE), [[-6 * factor]])


def test_exchange_is_measured_in_both_directions():
    sim = pair()
    result = TorqueMatrix({"disc": "star", "halo": "dm"}, method="direct", softening=[0.1, 0.5])(sim)
    assert result.sources == result.targets == ("disc", "halo")
    expected = 42 * G / 5.25**1.5
    np.testing.assert_allclose(result.torque[:, :, 2], [[0, -expected], [expected, 0]])
    np.testing.assert_allclose(result.defect, 0, atol=1e-20)
    assert result.complete and result.conservation_expected
    np.testing.assert_array_equal(result.overlap, np.eye(2))


def test_comparison_distinguishes_adjacent_ids_across_signed_and_unsigned_storage():
    node = GravitationalTorque("all", method="direct", id_field="iord")
    a, b = node(pair()), node(pair())
    a["ids"] = np.array([2**62, 42], dtype=np.int64)
    b["ids"] = np.array([2**62, 42], dtype=np.uint64)
    assert a.compare(b)["all"].torque.rms == 0
    b["ids"][0] += np.uint64(1)
    with pytest.raises(ValueError, match="IDs"):
        a.compare(b)


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_sample_errors_preserve_zero_sources_and_empty_selections(method):
    sim = pair()
    sim["mass"][0] = 0.0
    result = GravitationalTorque(["dm", "gas", "star"], method=method, check=8)(sim)
    assert tuple(result.errors) == result.sources
    for group in ("dm", "gas"):
        error = result.errors[group]
        np.testing.assert_array_equal(error.acceleration.absolute, [0.0, 0.0])
        assert np.isnan(error.torque.relative_rms)
        assert error.torque.rms == 0
    empty = TorqueMatrix(["dm", "star"], targets=["gas"], method=method, check=8)(sim)
    assert tuple(empty.errors) == empty.sources
    assert len(empty.errors["star"].acceleration.absolute) == 0
    assert np.isnan(empty.errors["star"].acceleration.rms)


def test_bins_keep_target_mass_and_map_rows():
    sim = pair()
    node = GravitationalTorque({"all": "all"}, method="direct")
    result = node(sim)
    radial = TorqueProfile([0, 1, 2], source=node)(sim)
    image = TorqueMap([-1, 0.5, 1], [-1, 0.5, 1, 2], source=node)(sim)
    np.testing.assert_array_equal(radial.count, [0, 2])
    assert np.isnan(radial.specific[:, 0]).all()
    assert image.torque.shape == (1, 3, 2, 3)
    np.testing.assert_allclose(image.torque[:, 0, 1], result.torque[:, 0])
    np.testing.assert_allclose(image.torque[:, 2, 0], result.torque[:, 1])
    np.testing.assert_allclose(image.torque.sum(axis=(1, 2)), result.total, atol=1e-19)


def mixed():
    sim = pynbody.new(dm=9, star=7, gas=5, bh=1, order="dm,star,gas,bh")
    rng = np.random.default_rng(987)
    sim["pos"] = SimArray(rng.normal(size=(len(sim), 3)), "kpc")
    sim["vel"] = SimArray(rng.normal(size=(len(sim), 3)), "km s^-1")
    sim["mass"] = SimArray(rng.uniform(0.1, 2.0, len(sim)), "Msol")
    sim["eps"] = SimArray(rng.uniform(100, 1100, len(sim)), "pc")
    sim["iord"] = np.arange(len(sim), dtype=np.uint64) + np.uint64(2**63)
    return sim


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_mixed_family_catalogues_against_one_independent_sum(method):
    sim = mixed()
    x, m, h = (np.asarray(sim[k]) for k in ("pos", "mass", "eps"))
    h = h / 1000
    center = [0.3, -0.1, 1.2]
    node = GravitationalTorque(softening="eps", center=center, method=method, theta=0, check=999)
    result = node(sim)
    assert result.sources == ("dm", "star", "gas", "bh")
    assert result.source_count.tolist() == [9, 7, 5, 1]
    np.testing.assert_array_equal(result.overlap, result.source_count)
    np.testing.assert_array_equal(result.check_indices, np.arange(len(sim)))
    for k, name in enumerate(result.sources):
        rows = np.flatnonzero(FamilyFilter(name)(sim))
        reference = np.zeros_like(x)
        for i, pos in enumerate(x):
            for j in rows:
                if i == j:
                    continue
                d = x[j] - pos
                reference[i] += G * m[j] * d / (d @ d + max(h[i], h[j]) ** 2) ** 1.5
        tau = np.cross(x - center, reference) * m[:, None]
        np.testing.assert_allclose(result.acceleration[k], reference, rtol=1e-12, atol=1e-19)
        np.testing.assert_allclose(result.torque[k], tau, rtol=1e-12, atol=1e-19)
        np.testing.assert_allclose(result.total[k], tau.sum(axis=0), atol=1e-18)
        assert result.errors[name].acceleration.relative_rms < 1e-13
    np.testing.assert_allclose(result.total.sum(axis=0), 0, atol=1e-18)
    result_again = GravitationalTorque("all", softening="eps", center=center, method="direct")(sim)
    np.testing.assert_allclose(result_again.acceleration[0], result.acceleration.sum(axis=0), atol=1e-19)


def test_only_a_target_selector_restricts_receivers_alone():
    sim = pair()
    node = GravitationalTorque("star", target="dm", method="direct")
    assert node(sim).projected[0, 0] > 0
    actual = node.filter(FamilyFilter("dm"))(sim)
    np.testing.assert_array_equal(actual.torque, 0)
    assert actual.source_count.tolist() == [0]
    np.testing.assert_array_equal(actual.indices, [0])


def test_torque_translates_and_rotates_as_a_vector_and_changes_origin_as_a_moment():
    sim = mixed()
    q = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])
    center = np.array([-1.0, 2, 0.5])
    axis = np.array([0.5, 1, -2.0])
    shift = np.array([7.0, 1.0, -2.0])
    args = {"method": "direct", "softening": "eps"}
    a = TorqueMatrix(center=center, axis=axis, **args)(sim)
    b = TorqueMatrix(center=center + shift, axis=axis, **args)(sim)
    np.testing.assert_allclose(b.torque, np.asarray(a.torque) - np.cross(shift, a.force), atol=1e-18)
    sim["pos"][:] = np.asarray(sim["pos"]) @ q.T + shift
    c = TorqueMatrix(center=q @ center + shift, axis=q @ axis, **args)(sim)
    np.testing.assert_allclose(c.torque, np.asarray(a.torque) @ q.T, atol=1e-18)
    np.testing.assert_allclose(c.projected, a.projected, atol=1e-18)


def test_rectangular_matrix_and_explicit_overlap_have_no_false_guarantees():
    sim = mixed()
    sources = {"inner": Sphere(1.2), "outer": ~Sphere(1.2)}
    targets = {"halo": "dm", "gas": "gas", "black_holes": "bh"}
    matrix = TorqueMatrix(sources, targets=targets, method="direct")(sim)
    assert matrix.torque.shape == (3, 2, 3)
    assert matrix.defect is None and not matrix.conservation_expected and not matrix.complete
    np.testing.assert_array_equal(matrix.overlap.sum(axis=1), matrix.target_count)
    for i, selector in enumerate(targets.values()):
        single = GravitationalTorque(sources, target=selector, method="direct")(sim)
        np.testing.assert_allclose(single.total, matrix.torque[i], atol=1e-19)
    for bad in ({"sources": ["all", "dm"]}, {"targets": ["all", "dm"]}):
        with pytest.raises(ValueError, match="overlap"):
            TorqueMatrix(**bad)(sim)
    shared = TorqueMatrix(["all", "dm"], allow_overlap=True, method="direct")(sim)
    assert shared.source_overlap == shared.target_overlap == 9
    assert not shared.conservation_expected
    np.testing.assert_array_equal(shared.overlap, [[22, 9], [9, 9]])


@pytest.mark.parametrize("kernel", ["plummer", "spline"])
def test_tree_reciprocity_is_diagnostic_and_not_enforced(kernel):
    rng = np.random.default_rng(209)
    sim = pynbody.new(dm=800, star=350, order="star,dm")
    sim["pos"] = SimArray(rng.normal(size=(len(sim), 3)), "kpc")
    sim["mass"] = SimArray(rng.uniform(1, 3, len(sim)), "Msol")
    kwargs = {"softening": 0.07, "kernel": kernel, "threads": 1}
    exact = TorqueMatrix(method="direct", **kwargs)(sim)
    approx = TorqueMatrix(theta=0.8, check=31, **kwargs)(sim)
    opened = TorqueMatrix(theta=0, **kwargs)(sim)
    assert exact.conservation_expected and opened.conservation_expected and not approx.conservation_expected
    assert np.max(exact.relative_defect) < 1e-13 < np.max(approx.relative_defect)
    np.testing.assert_allclose(opened.torque, exact.torque, atol=2e-16)
    np.testing.assert_allclose(approx.defect, approx.torque + approx.torque.swapaxes(0, 1))
    assert len(approx.check_indices) == 31
    assert np.any(approx.errors["dm"].torque.relative > 0)
    target = np.isin(np.arange(len(sim)), approx.check_indices)
    fast = GravitationalTorque(target=target, theta=0.8, **kwargs)(sim)
    ref = GravitationalTorque(target=target, method="direct", **kwargs)(sim)
    errors = fast.compare(ref)
    for name in fast.sources:
        np.testing.assert_allclose(errors[name].torque.absolute, approx.errors[name].torque.absolute, atol=1e-18)
        assert errors[name].acceleration.relative_rms < 0.2
    with pytest.raises(ValueError, match="Target"):
        ref.compare(GravitationalTorque(**kwargs)(sim))


def test_compact_seam_and_noncompact_minimum_image_are_different_cases():
    sim = pair()
    sim["pos"][:] = [[9.9, 1, 0], [0.1, 1.0, 0]]
    compact = TorqueMatrix(box_size="10000 pc", method="tree", theta=0)(sim)
    assert compact.conservation_expected and compact.compact
    np.testing.assert_allclose(compact.torque[0, 1], [0, 0, -21 * G / 0.2**2])
    with pytest.raises(ValueError, match="compact"):
        TorqueMatrix(box_size=10, center=[5, 1, 0])(sim)
    sim["pos"][1, 1] = 2
    seam = TorqueMatrix(box_size=10, center=[5, 1, 0], method="direct")(sim)
    assert not seam.conservation_expected and not seam.compact
    np.testing.assert_allclose(seam.force[0, 1], 21 * G * np.array([0.2, 1, 0]) / 1.04**1.5)
    np.testing.assert_allclose(seam.force[0, 1], -seam.force[1, 0])
    assert abs(seam.defect[0, 1, 2]) > 1e-5


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_coincident_rows_remain_distinct_and_massless_targets_see_acceleration(method):
    sim = pair()
    sim["pos"][0] = sim["pos"][1]
    with pytest.raises(ValueError, match="coincident"):
        GravitationalTorque(method=method)(sim)
    softened = GravitationalTorque(method=method, softening=[0, 0.1])(sim)
    np.testing.assert_array_equal(softened.acceleration, 0)
    np.testing.assert_array_equal(softened.overlap, [1, 1])
    sim["pos"][0] = [1, 0, 0]
    sim["mass"][0] = 0
    massless = GravitationalTorque("star", target="dm", method=method)(sim)
    assert massless.specific[0, 0, 2] > 0
    np.testing.assert_array_equal(massless.torque, 0)
    assert np.isnan(massless.profile([0, 2]).specific).all()


@pytest.mark.parametrize("order", [0, 3])
def test_distinct_unsoftened_coincidence_cannot_hide_inside_an_accepted_tree_node(order):
    sim = pynbody.new(dm=2, star=1, order="dm,star")
    sim["pos"] = SimArray([[0.0] * 3, [1.0] * 3, [0.0] * 3], "kpc")
    sim["mass"] = SimArray([0.01, 1.0, 1.0], "Msol")
    options = {"sources": "dm", "target": "star", "theta": 0.7, "leaf_capacity": 1, "multipole_order": order}
    with pytest.raises(ValueError, match="coincident"):
        GravitationalTorque(**options)(sim)
    softened = GravitationalTorque(**options, softening=0.02)(sim)
    expected = GravitationalTorque(**options, softening=0.02, method="direct")(sim)
    np.testing.assert_allclose(softened.acceleration, expected.acceleration, rtol=1e-13)


def test_physical_units_are_promoted_with_scale_factor_and_hubble_parameter():
    sim = pair()
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "kpc a h^-1"
    sim["mass"].units = "Msol h^-1"
    sim["vel"].units = "km s^-1 a^1/2"
    sim["eps"] = SimArray([250.0, 500.0], "pc a h^-1")
    result = GravitationalTorque(
        ["star"], target="dm", method="direct", center=["1 kpc", 0, 0], softening="eps", id_field="iord"
    )(sim)
    np.testing.assert_allclose(result.position, [[1, 0, 0]])
    np.testing.assert_allclose(result.velocity, [[0, np.sqrt(2), 0]])
    np.testing.assert_allclose(result.source_mass, [28])
    np.testing.assert_allclose(result.torque, [[[0, 0, 12 * G * 28 * 4 / 21**1.5]]])
    sim["vel"][:] = 0
    sim["pos"][:] = 0
    np.testing.assert_allclose(result.velocity, [[0, np.sqrt(2), 0]])
    np.testing.assert_allclose(result.position, [[1, 0, 0]])


def test_tracking_can_use_a_target_family_field_and_rejects_duplicate_ids():
    sim = mixed()
    sim.star["sid"] = np.arange(7, dtype="uint64") + np.uint64(2**63 + 100)
    result = GravitationalTorque(target=FamilyFilter("star") & Sphere("1.8 kpc"), id_field="sid")(sim)
    assert len(result.ids) > 0
    np.testing.assert_array_equal(result.ids, sim.star["sid"][result.indices - 9])
    sim.star["sid"][:] = 1
    with pytest.raises(ValueError, match="unique target IDs"):
        GravitationalTorque(target="star", id_field="sid")(sim)


def test_rows_cannot_be_reused_through_an_indexed_view():
    with pytest.raises(ValueError, match="Repeated particle rows"):
        TorqueMatrix()(pair()[np.array([0, 0, 1])])


def test_profile_geometry_projection_and_empty_targets():
    sim = pair()
    result = GravitationalTorque("star", axis=(1, 0, 0), method="direct")(sim)
    cylinder = result.profile(SimArray([0, 0.5, 2], "kpc"))
    sphere = result.profile([0, 0.5, 2], geometry="spherical")
    np.testing.assert_array_equal(cylinder.count, [1, 1])
    np.testing.assert_array_equal(sphere.count, [0, 2])
    image = result.map([-1, 1], [-0.5, 0.5], north=[0, 1, 0])
    np.testing.assert_array_equal(image.x_axis, [0, 0, -1])
    assert image.excluded == 1
    np.testing.assert_allclose(image.specific[0, 0, 0], result.specific[0, 0])
    empty = GravitationalTorque("star", target="bh", check=3)(sim)
    assert empty.torque.shape == (1, 0, 3)
    assert empty.profile([0, 2]).mass.dtype.kind == "f"
    np.testing.assert_array_equal(empty.total, 0)
    assert np.isnan(empty.map([0, 1], [0, 1]).specific).all()
    for edges in ([-1, 1], [1, 1]):
        with pytest.raises(ValueError):
            result.profile(edges)
    with pytest.raises(ValueError):
        result.map([0, 1], [0, 1], north=[2, 0, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sources": []},
        {"sources": ["dm", "dm"]},
        {"sources": {" ": "star"}},
        {"sources": ["bad-name"]},
        {"target": np.ones(2)},
        {"target": [True]},
        {"allow_overlap": 1},
        {"threads": -1},
        {"check": False},
        {"theta": np.nan},
        {"theta": -0.1},
        {"softening": -1},
        {"softening": [1]},
        {"softening": [1, np.inf]},
        {"axis": (0, 0, 0)},
        {"center": [0, 0]},
        {"method": "fast"},
        {"kernel": "unknown"},
        {"box_size": -1},
    ],
)
def test_invalid_catalogue_or_solver_specification(kwargs):
    with pytest.raises(ValueError):
        GravitationalTorque(**kwargs)(pair())


def test_reciprocity_matches_membership_across_reordered_catalogues():
    sim = mixed()
    groups = ["dm", "gas", "star", "bh"]
    order = np.array([1, 3, 0, 2])
    baseline = TorqueMatrix(groups, method="direct")(sim)
    targets = {"row" + str(i): groups[j] for i, j in enumerate(order)}
    actual = TorqueMatrix(groups, targets=targets, method="direct")(sim)
    assert actual.conservation_expected
    np.testing.assert_array_equal(actual.reciprocal_rows, np.argsort(order))
    for field in ("torque", "defect", "relative_defect", "force_defect"):
        np.testing.assert_allclose(actual[field], baseline[field][order])
    changed = TorqueMatrix(
        {"first": "dm", "rest": ~FamilyFilter("dm")},
        targets={"first": "star", "rest": ~FamilyFilter("star")},
        method="direct",
    )(sim)
    assert changed.defect is None and changed.complete and not changed.conservation_expected


def test_family_specific_lengths_and_tree_accuracy_options_replay():
    sim = mixed()
    lengths = {"dm": "250 pc", "star": "100 pc", "bh": "300 pc", "gas": "200 pc"}
    tree = GravitationalTorque(softening=lengths, leaf_capacity=4, multipole_order=2, theta=0)
    precomputed = CalculatorBase.from_key(tree.signature_key)(sim)
    ref = GravitationalTorque(softening=np.repeat([0.25, 0.1, 0.2, 0.3], [9, 7, 5, 1]), method="direct")(sim)
    np.testing.assert_allclose(precomputed.acceleration, ref.acceleration, atol=1e-20)
    assert precomputed.leaf_capacity == 4 and precomputed.multipole_order == 2
    with pytest.raises(ValueError, match="family"):
        GravitationalTorque(softening={"star": 1})(sim)
    for kwargs in ({"leaf_capacity": 0}, {"multipole_order": 6}, {"multipole_order": False}):
        with pytest.raises(ValueError):
            TorqueMatrix(**kwargs)(sim)


def test_source_tracking_under_reorder_and_a_mass_change_uses_exact_ids():
    from pynbodyext.properties import angular_momentum_budget

    sim = mixed()
    node = GravitationalTorque(["dm", "gas"], target="star", id_field="iord", softening="eps", method="direct")
    a = node(sim)
    sim.star["mass"][1] *= 3
    sim.star["vel"][1, 1] += 0.7
    sim = sim[np.r_[0:9, 15:8:-1, 16:22]]
    b = node(sim)
    assert a.ids[1] == b.ids[-2]
    times = SimArray([0.0, 1.0], "kpc s km^-1")
    chosen = [int(a.ids[1])]
    result = angular_momentum_budget([a, b], times, ids=chosen)
    assert result.ids == tuple(chosen) and result.matched.tolist() == [1]
    for k, label in enumerate(a.sources):
        np.testing.assert_allclose(result.gravity_by_source[label][0], 0.5 * (a.torque[k, 1] + b.torque[k, -2]))
    np.testing.assert_allclose(result.terms["gravity"], sum(result.gravity_by_source.values()))
    j0, j1 = np.cross(a.position[1], a.velocity[1]), np.cross(b.position[-2], b.velocity[-2])
    np.testing.assert_allclose(result.mass_change[0], float(a.mass[1]) * (j0 + j1))
    np.testing.assert_allclose(result.delta[0], float(a.mass[1]) * (3 * j1 - j0))


def test_reconstructed_gravity_and_recorded_angular_impulse_are_alternatives():
    from pynbodyext.properties import angular_momentum_budget

    sim = pair()
    node = GravitationalTorque("star", target="dm", method="direct", id_field="iord")
    a = node(sim)
    sim["vel"][0, 1] += 1
    b = node(sim)
    kick = SimArray([[0.0, 0.0, 3.0]], "Msol kpc km s^-1")
    data = angular_momentum_budget([a, b], [0, 1], impulses={"gravity": kick})
    np.testing.assert_array_equal(data.residual, 0)
    assert data.quadrature["gravity"].in_units("Msol kpc km s^-1")[0, 2] > 0
    assert data.terms["gravity"][0, 2] != data.quadrature["gravity"][0, 2]
    with pytest.raises(ValueError, match="already supplied"):
        angular_momentum_budget([a, b], [0, 1], torques={"gravity": SimArray(np.zeros((2, 3)), TORQUE)})
    with pytest.raises(ValueError, match="id_field"):
        angular_momentum_budget([GravitationalTorque("star")(sim)] * 2, [0, 1])
    overlap = GravitationalTorque(["all", "dm"], allow_overlap=True, id_field="iord")(sim)
    with pytest.raises(ValueError, match="Overlapping"):
        angular_momentum_budget([overlap] * 2, [0, 1])
    with pytest.raises(ValueError, match="consistent"):
        angular_momentum_budget([a, GravitationalTorque("dm", id_field="iord")(sim)], [0, 1])


def test_torque_history_rejects_inconsistent_images_and_accepts_equivalent_centers():
    from pynbodyext.properties import angular_momentum_budget

    sim = pair()
    sim["pos"][:] = [[0.1, 0.0, 0.0], [0.3, 1.0, 0.0]]

    def torque(center, box=10):
        return GravitationalTorque(
            "star", target="dm", method="direct", box_size=box, center=[center, 0, 0], id_field="iord"
        )(sim)

    a = torque(9.9)
    sim["pos"][:, 0] += 0.2
    b = torque(0.1)
    result = angular_momentum_budget([a, b], [0, 1])
    assert result.center_jumps[0] and not result.valid[0]
    corrected = angular_momentum_budget([a, b], [0, 1], center=[[9.9, 0, 0], [10.1, 0, 0]])
    assert corrected.valid[0] and not corrected.center_jumps[0]
    np.testing.assert_allclose(corrected.box_size.in_units("kpc"), [10, 10])
    with pytest.raises(ValueError, match="center"):
        angular_momentum_budget([a, b], [0, 1], center=[0.0, 0, 0])
    with pytest.raises(ValueError, match="box_size"):
        angular_momentum_budget([a, b], [0, 1], box_size=10)
    with pytest.raises(ValueError, match="periodic"):
        angular_momentum_budget([a, torque(0.1, box=None)], [0, 1])


def test_plummer_concentrated_group_preserves_reciprocal_torque_beyond_2_8_lengths():
    sim = pynbody.new(dm=2, star=1, order="dm,star")
    sim["pos"] = SimArray([[1.0, 0, 1e-7], [1.0, 0, -1e-7], [1.0, 2.81, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 1.0, 1.0], "Msol")
    options = {"softening": {"dm": 0.1, "star": 1.0}, "leaf_capacity": 1, "theta": 0.5}
    measured = TorqueMatrix(["dm", "star"], **options)(sim)
    expected = -2 * G * 2.81 / (2.81**2 + 1 + 1e-14) ** 1.5
    np.testing.assert_allclose(measured.projected[1, 0], expected, rtol=1e-13)
    assert measured.relative_defect[1, 0] < 1e-13
    point = GravitationalTorque(["dm"], target="star", check=1, **options)(sim)
    np.testing.assert_allclose(point.total_projected, [expected], rtol=1e-13)
