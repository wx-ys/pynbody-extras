"""SubLink cutouts use file-local rows, tree IDs and per-snapshot IDs independently."""

import h5py
import numpy as np
import pytest

from pynbodyext.core import _sublink_io as io


def tree():
    # ID 101 and its two progenitors form a subtree inside the first tree.
    return {
        "SubhaloID": np.array([100, 101, 102, 103, 104, 500]),
        "SnapNum": np.array([99, 98, 97, 96, 98, 99], dtype=np.int16),
        "SubfindID": np.array([7, 5, 5, 3, 9, 2], dtype=np.uint32),
        "DescendantID": np.array([-1, 100, 101, 101, 100, -1]),
        "FirstProgenitorID": np.array([101, 102, -1, -1, -1, -1]),
        "NextProgenitorID": np.array([-1, 104, 103, -1, -1, -1]),
        "TreeID": np.array([1, 1, 1, 1, 1, 2]),
        "LastProgenitorID": np.array([104, 103, 102, 103, 104, 500]),
        "SubhaloMassType": np.ones((6, 6)),
        "count": 6,
    }


def write_file(tmp_path, columns):
    path = tmp_path / "tree_extended.0.hdf5"
    with h5py.File(path, "w") as handle:
        for name, values in columns.items():
            handle[name] = values
    return path


def test_root_reads_only_topology_slice_and_preserves_external_pointers(tmp_path, monkeypatch):
    columns = tree()
    path = write_file(tmp_path, columns)
    reads = {}
    original = h5py.Dataset.__getitem__

    def track(dataset, key, *args, **kwargs):
        reads.setdefault(dataset.name, []).append(key)
        return original(dataset, key, *args, **kwargs)

    monkeypatch.setattr(io, "_BLOCK_ROWS", 2)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", track)
    result = io.read_columns(path, root=(98, 5))
    assert set(result) == {*io.FIELDS, "TreeID", "NextProgenitorID"}
    for name, values in result.items():
        np.testing.assert_array_equal(values, columns[name][1:4])
    assert "/SubhaloMassType" not in reads and "/count" not in reads
    assert reads["/DescendantID"] == [slice(1, 4)]
    assert reads["/SubfindID"][:3] == [slice(0, 2), slice(2, 4), slice(4, 6)]
    assert result["DescendantID"][0] == 100 and result["NextProgenitorID"][0] == 104


def test_mapping_and_file_return_the_same_columns_without_an_offset_index(tmp_path):
    columns = tree()
    del columns["LastProgenitorID"]
    columns["TreeID"] = np.array([2**53 + 1] * 5 + [2**63 - 1], dtype=np.uint64)
    path = write_file(tmp_path, columns)
    for source in (columns, str(path)):
        for root in (None, (98, 5)):
            result = io.read_columns(source, root=root)
            assert set(result) == {*io.FIELDS, "TreeID", "NextProgenitorID"}
            for name, array in result.items():
                assert array.dtype.kind in "iu"
                np.testing.assert_array_equal(array, columns[name])


def test_mapping_supports_minimal_columns_and_single_leaf():
    columns = tree()
    minimal = {name: columns[name].tolist() for name in io.FIELDS}
    assert set(io.read_columns(minimal)) == set(io.FIELDS)
    leaf = io.read_columns(columns, root=(97, 5))
    assert leaf["SubhaloID"].tolist() == [102]


@pytest.mark.parametrize("has_offset", [True, False])
def test_root_must_be_present_and_unique_across_blocks(tmp_path, monkeypatch, has_offset):
    columns = tree()
    if not has_offset:
        del columns["LastProgenitorID"]
    columns["SubfindID"][-1] = 7
    path = write_file(tmp_path, columns)
    monkeypatch.setattr(io, "_BLOCK_ROWS", 2)
    with pytest.raises(KeyError):
        io.read_columns(path, root=(99, 404))
    with pytest.raises(ValueError, match="root"):
        io.read_columns(path, root=(99, 7))


@pytest.mark.parametrize(
    "name, values",
    [
        ("DescendantID", np.arange(5)),
        ("FirstProgenitorID", np.zeros((6, 1), dtype=int)),
        ("SnapNum", np.zeros(6, dtype=bool)),
        ("SubfindID", np.arange(6.0)),
        ("SubhaloID", np.full(6, 2**63, dtype=np.uint64)),
        ("NextProgenitorID", np.zeros(6, dtype=float)),
        ("TreeID", np.array(4)),
    ],
)
def test_invalid_topology_columns_fail_before_conversion(tmp_path, name, values):
    columns = {**tree(), name: values}
    for source in (columns, write_file(tmp_path, columns)):
        with pytest.raises(ValueError, match=name):
            io.read_columns(source)


def test_missing_required_column():
    columns = tree()
    del columns["SubfindID"]
    with pytest.raises(ValueError, match="SubfindID"):
        io.read_columns(columns)


@pytest.mark.parametrize(
    "field, row, value",
    [("LastProgenitorID", 1, 100), ("LastProgenitorID", 1, 110), ("SubhaloID", 2, 222), ("TreeID", 2, 999)],
)
def test_invalid_depth_first_interval(tmp_path, field, row, value):
    columns = tree()
    columns[field][row] = value
    with pytest.raises(ValueError, match=field):
        io.read_columns(write_file(tmp_path, columns), root=(98, 5))
