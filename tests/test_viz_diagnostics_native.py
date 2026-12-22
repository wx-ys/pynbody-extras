"""Validate optional cell-edge and inverse-distance numerical kernels."""

import numpy as np
import pytest
from native_helpers import require_native


def test_native_diagnostic_shapes_and_nonfinite_values():
    require_native()
    from pynbodyext import _native as native

    d = np.array([[0.0, 1.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0]])
    idx = np.array([[0, 1], [0, 1], [0, 2], [2, 2]], dtype=np.intp)
    a = np.array([2.0, 7.0, np.nan])
    np.testing.assert_allclose(native.viz_idw(d, idx, a, 2.0), [2.0, 6.0, 2.0, np.nan], equal_nan=True)
    with pytest.raises(ValueError):
        native.viz_idw(d, idx + 1, a, 2.0)
    with pytest.raises(ValueError):
        native.viz_idw(-d, idx, a, 2.0)
    with pytest.raises(ValueError):
        native.viz_idw(d, idx[:1], a, 2.0)
    with pytest.raises(ValueError):
        native.viz_idw(d, idx, a, 0.0)
    with pytest.raises(ValueError):
        native.viz_edges(idx[0], False)
    labels = np.array([[0, 0, 1], [0, 0, 1], [-1, -1, 1]], dtype=np.intp)
    np.testing.assert_array_equal(native.viz_edges(labels, False), [[0, 1, 1], [0, 1, 1], [0, 0, 0]])
    np.testing.assert_array_equal(native.viz_edges(labels, True), [[1, 1, 1], [1, 1, 1], [0, 0, 0]])
