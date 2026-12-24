"""``get_array`` / ``has_array`` must see derived arrays that ``keys()`` hides."""

from __future__ import annotations

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.util.arrays import get_array, has_array, lengths_in_kpc


class _FakeSim:
    """Snapshot stand-in where every array is 'derived' (absent from keys())."""

    def __init__(self, data: dict) -> None:
        self._data = data

    def keys(self) -> list[str]:
        return []  # stored arrays only — derived ones are invisible here

    def __getitem__(self, name: str) -> object:
        return self._data[name]


def test_get_array_returns_derived_array_despite_empty_keys() -> None:
    sim = _FakeSim({"smooth": np.array([1.0, 2.0])})
    assert list(sim.keys()) == []
    arr = get_array(sim, "smooth")
    assert arr is not None
    assert list(arr) == [1.0, 2.0]


def test_get_array_returns_default_when_missing() -> None:
    sim = _FakeSim({})
    assert get_array(sim, "smooth") is None
    assert get_array(sim, "smooth", default=0.0) == 0.0


def test_has_array_reflects_derived_arrays() -> None:
    sim = _FakeSim({"smooth": np.array([1.0])})
    assert has_array(sim, "smooth") is True
    assert has_array(sim, "missing") is False


def test_coordinate_sequences_preserve_scalar_conversion_and_reject_nested_units() -> None:
    triple = [SimArray(500.0, "pc"), "2 kpc", 1.0]
    np.testing.assert_allclose(lengths_in_kpc(triple), [0.5, 2.0, 1.0])
    with pytest.raises(ValueError, match="unit"):
        lengths_in_kpc([[SimArray(500.0, "pc"), 1.0, 1.0]])
    with pytest.raises(ValueError, match="mask"):
        lengths_in_kpc([np.ma.array(500.0, mask=True), "2 kpc", 1.0])


def test_convert_single_precision_positions_in_double_precision() -> None:
    xyz = SimArray([[12_345_678, 0, 0]], "pc", dtype=np.float32)
    converted = lengths_in_kpc(xyz)
    np.testing.assert_allclose(converted, [[12_345.678, 0, 0]], atol=1e-11, rtol=0)
    np.testing.assert_array_equal(xyz, [[12_345_678, 0, 0]])
