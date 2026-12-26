"""Regression gates for the SPH timing harness."""

import numpy as np
import pytest


def test_numerical_gate_accepts_nan_support_and_rejects_drift():
    from benchmarks.compare import sph_render as bench

    a = np.array([[1.0, 2.0], [np.nan, 4.0]])
    assert bench.compare(a, a.copy(), exact=True)["changed"] == 0
    b = a.copy()
    b[0, 0] = 2.0
    with pytest.raises(AssertionError):
        bench.compare(a, b, exact=True)
    assert bench.compare(a, b, exact=False)["changed"] == 1
    b = a.copy()
    b[1, 0] = 0.0
    with pytest.raises(AssertionError):
        bench.compare(a, b, exact=True)


def test_benchmark_exercises_independent_and_batch_paths():
    from benchmarks.compare import sph_render as bench

    result = bench.synthetic(4096, 32, 2, 1)
    assert result["calls"] == {"independent": 5, "serial": 4, "parallel": 4}
    assert result["particles"] == 4096
    assert all(v["changed"] == 0 for v in result["parallel"].values())
