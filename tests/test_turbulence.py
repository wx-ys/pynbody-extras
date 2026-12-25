"""Analytic particle velocity gradients and velocity differences."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.turbulence import Turbulence, VelocityStructureFunction


@pytest.fixture
def flow():
    sim = pynbody.new(gas=5)
    sim["pos"] = SimArray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [2.0, 0.0, 0.0]], "kpc")
    sim["vel"] = SimArray(np.asarray(sim["pos"]) @ np.array([[1, 3, 0], [-3, 2, 0], [0, 0, 3]]) + [0, 0, 2], "km s^-1")
    sim["cs"] = SimArray(np.full(5, 500.0), "m s^-1")
    return sim


def test_affine_field_decomposes_into_expansion_rotation_and_shear(flow):
    result = Turbulence(neighbours=4)(flow)
    np.testing.assert_allclose(result["mach"], np.linalg.norm(flow["vel"], axis=1) / 0.5)
    assert result["mach"].units.is_dimensionless()
    for name, expected in {
        "divergence": 6,
        "vorticity": [0.0, 0.0, 6.0],
        "shear": np.diag([-1.0, 0.0, 1.0]),
        "velocity_gradient": [[1.0, -3.0, 0.0], [3.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
    }.items():
        values = result[name].in_units("km s^-1 kpc^-1")
        np.testing.assert_allclose(values, np.broadcast_to(expected, values.shape), atol=1e-12)


def test_boost_and_periodic_gradient_are_consistent(flow):
    base = Turbulence()(flow)
    flow["pos"][:2, 0] += 10
    flow["vel"][:, 1] += 1.0e6
    del flow["cs"]
    current = Turbulence(box_size="10000 pc", sound_speed_field=None)(flow)
    np.testing.assert_allclose(current["velocity_gradient"], base["velocity_gradient"], atol=1e-12)
    assert "mach" not in current


def test_singular_neighbourhood_returns_missing_gradients_but_defined_mach(flow):
    flow["pos"][:, 2] = 0
    flow["pos"][1] = flow["pos"][2]
    data = Turbulence()(flow)
    assert np.isnan(data["divergence"]).all()
    assert np.isfinite(data["mach"]).all()
    assert np.isnan(Turbulence()(flow[:2])["shear"]).all()


def test_velocity_structure_splits_ordered_lags_without_double_counts(flow):
    flow["pos"][:, 0] = [0.0, 1.0, 2.0, 0.0, 8.0]
    flow["pos"][:, 1:] = 0.0
    flow["vel"][:] = np.asarray(flow["pos"])[:, :1] * [3.0, 4.0, 0.0]
    # Ignore the coincident pair, the separation at the upper edge and the distant point.
    data = VelocityStructureFunction([0, 1, "2000 pc", "3 kpc"])(flow)
    np.testing.assert_array_equal(data["count"], [0, 3, 2])
    np.testing.assert_allclose(data["separation_edges"].in_units("kpc"), [0, 1, 2, 3])
    for name, factor in [("total", 25.0), ("longitudinal", 9.0), ("transverse", 16.0)]:
        np.testing.assert_allclose(data[name].in_units("km^2 s^-2"), [np.nan, factor, 4 * factor])
    first = VelocityStructureFunction([1, 3], order=1)(flow)
    np.testing.assert_allclose(first["total"].in_units("km s^-1"), [7.0])


def test_minimum_image_pair_and_replay_with_portable_results(flow):
    flow["pos"][4, 0] = 9.5
    data = Pipeline({"flow": Turbulence(neighbours=3), "pairs": VelocityStructureFunction([0, 0.6], box_size=10)})
    replay = CalculatorBase.from_key(data.signature_key)
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(replay(flow)))
    np.testing.assert_array_equal(result["pairs"]["count"], [1])
    np.testing.assert_allclose(result["pairs"]["total"], [40.0])
    assert len(result["flow"]["mach"]) == len(flow)


def test_empty_results_and_no_sound_model_derivation(flow, monkeypatch):
    with pytest.warns(UserWarning, match="no particles"):
        assert Turbulence()(flow[:0])["shear"].shape == (0, 3, 3)
    assert np.isnan(VelocityStructureFunction([0.0, 1.0])(flow[:1])["total"]).all()
    flow["cs"][0] = 0
    with pytest.raises(ValueError, match="positive"):
        Turbulence()(flow)
    del flow["cs"]
    monkeypatch.setattr(flow, "_derive_array", lambda *_: pytest.fail("unexpected sound model"))
    with pytest.raises(KeyError):
        Turbulence()(flow)


def test_periodic_batches_agree_with_all_pairs_in_cosmological_units(monkeypatch):
    from pynbodyext.extensions.properties import turbulence

    # Exercise individual queries that exceed the batch target and chunks
    # spanning several queries. Take the reference from explicit pair arrays.
    rng = np.random.default_rng(390)
    n = 47
    sim = pynbody.new(gas=n)
    sim.properties.update({"a": 0.25, "h": 0.5})
    sim["pos"] = SimArray(rng.uniform(-5, 5, (n, 3)), "kpc a h^-1")
    sim["vel"] = SimArray(rng.normal(size=(n, 3)), "km s^-1 a^1/2")
    xyz = np.asarray(sim["pos"]) / 2
    velocity = np.asarray(sim["vel"]) / 2
    i, j = np.triu_indices(n, k=1)
    dx = (xyz[j] - xyz[i] + 2.5) % 5 - 2.5
    dv = velocity[j] - velocity[i]
    lag = np.linalg.norm(dx, axis=1)
    edges = np.array([0, 1, 2, 3])
    expected = np.histogram(lag, bins=edges)[0]
    mean = np.histogram(lag, bins=edges, weights=np.sum(dv**2, axis=1))[0] / expected
    for batch in (3, 200):
        monkeypatch.setattr(turbulence, "_BATCH", batch)
        result = VelocityStructureFunction(SimArray(edges.astype(float), "kpc"), box_size="5 kpc")(sim)
        np.testing.assert_array_equal(result["count"], expected)
        np.testing.assert_allclose(result["separation_edges"], edges)
        np.testing.assert_allclose(result["total"], mean)
        np.testing.assert_allclose(result["longitudinal"] + result["transverse"], mean)


@pytest.mark.parametrize(
    "options", [{"neighbours": 2}, {"neighbours": True}, {"box_size": 0.0}, {"sound_speed_field": ""}]
)
def test_invalid_turbulence_inputs(flow, options):
    with pytest.raises(ValueError):
        Turbulence(**options)(flow)


@pytest.mark.parametrize("edges,order", [([], 1), ([0], 2), ([-1, 1], 2), ([1, 1], 2), ([0, 1], False), ([0, 1], 0)])
def test_invalid_pair_inputs(flow, edges, order):
    with pytest.raises(ValueError):
        VelocityStructureFunction(edges, order=order)(flow)
