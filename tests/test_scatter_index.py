"""The native slab index yields image ordinals in the original expansion order."""

import weakref

import numpy as np
import pytest
from native_helpers import require_native


@pytest.fixture
def index_type():
    require_native()
    from pynbodyext import _native

    return _native.ScatterIndex


def _rows(*values):
    return np.asarray(values, dtype=np.intp)


def test_half_open_events_keep_order_and_duplicate_images(index_type):
    # Two equal intervals can belong to separate periodic copies. Images
    # entering a later slab may precede an already active image.
    first = _rows(3, 0, 1, 3, 0, 7, 1, 9, 5)
    stop = _rows(4, 3, 6, 4, 0, 9, 1, 9, 5)
    index = index_type(first=first, stop=stop, slab_stops=_rows(3, 4, 6, 7, 9))
    slabs = [index.next() for _ in range(5)]
    for actual, expected in zip(slabs, [[1, 2], [0, 2, 3], [2], [], [5]], strict=True):
        assert actual.dtype == np.intp and actual.ndim == 1 and actual.flags.owndata
        np.testing.assert_array_equal(actual, expected)
    for _ in range(2):
        with pytest.raises(StopIteration):
            index.next()


@pytest.mark.parametrize("count", [0, 1, 63, 64, 65, 129, 2049])
@pytest.mark.parametrize("uniform", [False, True])
def test_bitset_matches_full_interval_scan(index_type, count, uniform):
    rng = np.random.default_rng(834)
    bounds = rng.integers(0, 54, size=(2, count), dtype=np.intp)
    first, stop = np.sort(bounds, axis=0)
    stops = np.arange(1, 54, dtype=np.intp) if uniform else _rows(1, 7, 8, 31, 32, 48, 53)
    index = index_type(first[::-1], stop[::-1], stops)
    low = 0
    for high in stops:
        expected = np.flatnonzero(((first < stop) & (first < high) & (stop > low))[::-1])
        actual = index.next()
        np.testing.assert_array_equal(actual, expected)
        actual.fill(-1)
        low = high


def test_owns_events_after_borrowing_strided_unaligned_inputs(index_type):
    last = np.iinfo(np.intp).max
    first = np.ndarray(3, np.intp, buffer=bytearray(3 * np.dtype(np.intp).itemsize + 1), offset=1)
    first[:] = [last - 1, 0, 3]
    stop = np.broadcast_to(_rows(last), 3)
    stops = _rows(last, 9, last - 1, 1, 3)[::-2]
    references = [weakref.ref(a) for a in (first, stop, stops)]
    index = index_type(first, stop, stops)
    first.fill(0)
    stops.fill(0)
    del first, stop, stops
    assert all(ref() is None for ref in references)
    np.testing.assert_array_equal(index.next(), [1])
    np.testing.assert_array_equal(index.next(), [1, 2])
    np.testing.assert_array_equal(index.next(), [0, 1, 2])


@pytest.mark.parametrize("arg", [0, 1, 2])
def test_only_one_dimensional_native_intp_arrays(index_type, arg):
    inputs = [_rows(0), _rows(1), _rows(1)]
    original = inputs[arg]
    inputs[arg] = original[:, None]
    with pytest.raises(ValueError):
        index_type(*inputs)
    for invalid in (original.astype(float), original.astype(original.dtype.newbyteorder()), original.tolist()):
        inputs[arg] = invalid
        with pytest.raises(TypeError):
            index_type(*inputs)


@pytest.mark.parametrize(
    "first,stop,stops",
    [
        ([0], [], [1]),
        ([], [], []),
        ([], [], [0]),
        ([], [], [-1, 2]),
        ([], [], [1, 1, 2]),
        ([], [], [3, 2]),
        ([-1], [0], [1]),
        ([2], [1], [2]),
        ([0], [3], [2]),
    ],
)
def test_rejects_invalid_ranges_and_slab_edges(index_type, first, stop, stops):
    with pytest.raises(ValueError):
        index_type(_rows(*first), _rows(*stop), _rows(*stops))


def test_checks_workspace_before_reading_or_allocating_large_arrays(index_type):
    # Zero strides describe a logical input just over the event budget.
    huge = np.broadcast_to(_rows(0), 2**25)
    with pytest.raises(OverflowError, match="workspace"):
        index_type(huge, huge, _rows(1))
    with pytest.raises(OverflowError, match="workspace"):
        index_type(_rows(), _rows(), huge)
