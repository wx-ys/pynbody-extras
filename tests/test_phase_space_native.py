"""Exact variable-metric searches, ownership and native input contracts."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.properties import phase_space_density
from pynbodyext.util import deps


def tree_type():
    require_native()
    from pynbodyext import _native

    return _native._PhaseSpaceTree


def test_variable_metric_native_exact_against_exhaustive_with_exclusions_and_owned_storage():
    rng = np.random.default_rng(190)
    points = rng.normal(size=(512, 6))
    points[1:10] = points[0]
    raw = rng.normal(size=(8, 6, 6))
    transform = np.tril(np.linalg.inv(np.linalg.cholesky(raw @ raw.transpose(0, 2, 1) + 0.01 * np.eye(6))))
    transform[:, 3:, 3:] *= np.logspace(-3, 3, len(raw))[:, None, None]
    source = points[::-1].copy()
    original = transform.copy()
    tree = tree_type()(points[::-1], transform)
    points[:] = np.nan
    transform[:] = np.nan
    query = source[::3]
    skip = np.arange(0, len(source), 3, dtype=np.intp)
    labels = np.arange(len(query), dtype=np.intp) % len(raw)
    for workers in (1, 3):
        d2, ids = tree.query(query, skip, labels, 21, workers)
        for i, probe in enumerate(query):
            expected = np.sum(((source - probe) @ original[labels[i]].T) ** 2, axis=1)
            expected[skip[i]] = np.inf
            ranked = np.argsort(expected, kind="stable")[:21]
            np.testing.assert_allclose(d2[i], expected[ranked], rtol=5e-13)
            np.testing.assert_array_equal(ids[i], ranked)


@pytest.mark.parametrize("metric", ["adaptive", "block"])
@pytest.mark.parametrize("independent", [False, True])
def test_native_matches_independent_whitened_search(monkeypatch, metric, independent):
    tree_type()
    rng = np.random.default_rng(565)
    x, v = rng.normal(size=(2, 3000, 3))
    v[:, 0] += 20 * x[:, 1]
    m = rng.lognormal(size=len(x))
    query = (x[:83] - 0.5, v[:83]) if independent else None
    options = {"query": query, "k": 31, "metric": metric, "leaf_size": 180, "batch_size": 512}
    fast = phase_space_density(x, v, m, **options, workers=3)
    native = deps._native_symbol
    monkeypatch.setattr(
        deps, "_native_symbol", lambda name, default=None: None if name == "_PhaseSpaceTree" else native(name, default)
    )
    reference = phase_space_density(x, v, m, **options)
    for key in ("f", "neff", "support_volume", "position_width", "velocity_width"):
        np.testing.assert_allclose(fast[key], reference[key], rtol=2e-12)


def test_native_validates_dimensions_finite_values_and_limits():
    tree = tree_type()
    x = np.zeros((11, 6))
    metric = np.eye(6)[None]
    for bad in (x[:, :3], np.full_like(x, np.inf), x[:0]):
        with pytest.raises(ValueError):
            tree(bad, metric)
    for bad in (metric[0], -metric, np.ones_like(metric), metric[:0]):
        with pytest.raises(ValueError):
            tree(x, bad)
    index = tree(x, metric)
    labels = np.zeros(len(x), dtype=np.intp)
    for bad in (labels - 1, labels + 1, labels[:2]):
        with pytest.raises(ValueError):
            index.query(x, None, bad, 3, 1)
    for skip, k, workers in ((labels + 11, 3, 1), (labels, 11, 1), (None, 12, 1), (None, 0, 1), (None, 4, 0)):
        with pytest.raises(ValueError):
            index.query(x, skip, labels, k, workers)
