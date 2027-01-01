"""Check reductions of several independent measurements on a shared batch of chords."""

import numpy as np
import pytest

from pynbodyext.imaging.volume import transfer
from pynbodyext.imaging.volume._reduce import reduce_projections


@pytest.mark.parametrize("cartesian", [True, False])
def test_independent_masks_empty_segments_and_weight_support(monkeypatch, cartesian):
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    fields = {"rho": np.array([1, 2, 0, np.inf, np.nan, 0, 0]), "temp": np.array([10, 40, 50, 60, 70, np.nan, np.inf])}
    specs = [
        ("column", "integral", "rho", None),
        ("mean", "mean", "temp", "rho"),
        ("volume_mean", "mean", "temp", None),
        ("finite", "coverage", "temp", None),
        ("density_coverage", "coverage", "rho", None),
    ]
    result = reduce_projections(
        fields,
        specs,
        np.array([1, 2, 1, 1, 1, 3, 1.0]),
        np.array([0, 0, 4, 5, 7, 7]),
        np.full(5, 6.0),
        cartesian=cartesian,
    )
    expected = [
        [np.nan, 5, np.nan, 0, np.nan],
        [np.nan, 34, np.nan, np.nan, np.nan],
        [np.nan, 40, 70, np.nan, np.nan],
        [0, 5 / 6, 1 / 6, 0, 0],
        [0, 4 / 6, 0, 4 / 6, 0],
    ]
    np.testing.assert_allclose(result, expected)
    empty = reduce_projections(
        {key: a[:0] for key, a in fields.items()},
        specs,
        np.array([]),
        np.zeros(3, dtype=np.intp),
        np.ones(2),
        cartesian=cartesian,
    )
    assert np.isnan(empty[:3]).all()
    np.testing.assert_array_equal(empty[3:], 0.0)


@pytest.mark.parametrize("cartesian", [True, False])
def test_signed_residual_uses_the_declared_reducer_for_each_geometry(cartesian):
    x = np.array([1.0e17, 4.0, -1.0e17, 2.0])
    dl = np.ones(len(x))
    args = (
        {"v": x},
        [("vel", "integral", "v", None), ("avg", "mean", "v", None)],
        dl,
        np.array([0, 4]),
        np.array([4.0]),
    )
    # Four equal chords leave 4 + 2 after the opposite extremes cancel.
    # The Voronoi path retains its existing segmented reduction.
    integral = 6.0 if cartesian else np.add.reduceat(x, [0])[0]
    expected = (integral, integral / 4)
    np.testing.assert_array_equal(reduce_projections(*args, cartesian=cartesian)[:, 0], expected)


def test_voronoi_negative_weights_are_ignored_and_fraction_clipped():
    fields = {"v": np.array([1.0, -2.0]), "w": np.array([-5.0, 7.0])}
    specs = [("positive", "mean", "v", "w"), ("finite", "coverage", "v", None)]
    result = reduce_projections(fields, specs, np.ones(2), np.array([0, 2]), np.ones(1), cartesian=False)
    np.testing.assert_array_equal(result[:, 0], [-2.0, 1.0])


def test_numpy_path_rejects_malformed_modes_and_fractional_offsets(monkeypatch):
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    fields = {"x": np.ones(3)}
    args = (np.ones(3), np.array([0, 1, 3]), np.ones(2))
    for spec in (("i", "invalid", "x", None), ("i", "integral", "x", "x")):
        with pytest.raises(ValueError):
            reduce_projections(fields, [spec], *args, cartesian=True)
    with pytest.raises(ValueError):
        reduce_projections(
            fields, [("i", "integral", "x", None)], args[0], np.array([0, 1.5, 3]), args[2], cartesian=True
        )
