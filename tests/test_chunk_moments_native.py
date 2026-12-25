"""One pass through strided columns with the existing anchored block estimator."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.extensions.properties import particle_chunks as chunks


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("closed", [True, False])
def test_native_profiles_match_ordered_numpy_blocks(monkeypatch, weighted, closed):
    require_native()
    kernel = chunks._native_moments()
    assert kernel is not None
    rng = np.random.default_rng(334)
    n = 2007
    pos = rng.uniform(-0.3, 1.1, (n, 3)).astype(np.float32)[::-1]
    pos[:5, 0] = [0, 0.5, 1, np.nan, np.inf]
    pos[:5, 1] = 0
    vel = (rng.normal(size=(n, 6)) + 1e13)[:, ::-2]
    mass = rng.uniform(0.1, 2, n).astype(np.float32)
    mass[::7] = 0
    mass[3:5] = np.nan  # Invalid coordinates exclude even an invalid weight.
    vel[3:5] = np.inf
    for a in (pos, vel, mass):
        a.flags.writeable = False
    source = {"x": pos[:, 0], "y": pos[:, 1], "vel": vel, "mass": mass}
    axes = {"y": [0, 0.3, 0.9, 1.0, 1.2], "x": [0, 0.5, 1.0]}
    calls = []

    def check(coords, edges, include, weights, fields, *state):
        calls.append(len(coords[0]))
        assert all(np.shares_memory(c, pos) for c in coords)
        assert np.shares_memory(fields[0], vel)
        assert np.shares_memory(fields[1], mass)
        assert (weights is None) if not weighted else np.shares_memory(weights, mass)
        return kernel(coords, edges, include, weights, fields, *state)

    def run():
        parts = chunks.iter_particle_chunks(source, source.keys(), chunk_size=153)
        return chunks.chunked_profile(
            parts, axes, ["vel", "mass"], weight_field="mass" if weighted else None, include_rightmost=closed
        )

    monkeypatch.setattr(chunks, "_native_moments", lambda: check)
    native = run()
    assert sum(calls) == n and max(calls) == 153
    monkeypatch.setattr(chunks, "_native_moments", lambda: None)
    reference = run()
    for key in ("count", "weight", "excluded_count", "total_count"):
        np.testing.assert_array_equal(native[key], reference[key])
    for name, stats in reference["fields"].items():
        for key, expected in stats.items():
            actual = native["fields"][name][key]
            assert actual.units == expected.units
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}.{key}")


def test_selected_rows_zero_weights_and_finite_checks():
    require_native()
    assert chunks._native_moments() is not None
    cols = {"x": np.array([0.5, 0.5, 1.5]), "v": SimArray([4.0, 3.0, 9.0], "K"), "w": np.array([0.0, 1.0, 0.0])}

    def calc():
        return chunks.chunked_profile([cols], {"x": [0, 1, 2]}, ["v"], weight_field="w")

    out = calc()
    np.testing.assert_array_equal(out["count"], [2, 1])
    np.testing.assert_array_equal(out["fields"]["v"]["sum"], [7, 9])
    np.testing.assert_array_equal(out["fields"]["v"]["mean"], [3, np.nan])
    cols["v"][0] = np.nan
    with pytest.raises(ValueError, match="finite field"):
        calc()


def test_mixed_numpy_and_native_chunks_share_the_same_accumulators():
    require_native()
    unaligned = np.ndarray((1,), dtype=np.float64, buffer=bytearray(9), offset=1)
    unaligned[0] = 5.0
    assert not unaligned.flags.aligned
    parts = ({"x": np.zeros(1), "v": values} for values in (unaligned, np.array([11.0])))
    data = chunks.chunked_profile(parts, {"x": [0, 1]}, ["v"])
    np.testing.assert_array_equal(data["fields"]["v"]["mean"], [8.0])
    np.testing.assert_allclose(data["fields"]["v"]["variance"], [9.0], rtol=1e-15)


def test_reject_invalid_buffers_before_native_reduction():
    require_native()
    kernel = chunks._native_moments()
    assert kernel is not None
    x = np.array([0.5, 1.0])
    edges = [np.array([0.0, 1.0])]
    n = np.zeros(1, dtype=np.int64)
    w = np.zeros(1)
    state = [np.zeros(1) for _ in range(5)]
    with pytest.raises(ValueError):
        kernel([x], edges, True, None, [x], n, w, [[*state[:-1], np.zeros(2)]])
    with pytest.raises(ValueError):
        kernel([x], edges, True, x[:1], [x], n, w, [state])
    with pytest.raises(ValueError):
        kernel([x], [edges[0][::-1]], True, None, [x], n, w, [state])
    n.flags.writeable = False
    with pytest.raises(ValueError):
        kernel([x], edges, True, None, [x], n, w, [state])
