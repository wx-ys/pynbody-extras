"""Require locally embedded numeric datasets for visualization products."""

from typing import Any


def _dataset(file: Any, name: str) -> Any:
    import h5py

    if not isinstance(file.get(name, getlink=True), h5py.HardLink):
        raise ValueError("Expected a local dataset.")
    ds = file[name]
    if not isinstance(ds, h5py.Dataset) or ds.is_virtual or ds.external or ds.dtype.kind not in "biufc":
        raise ValueError("Expected an embedded numerical dataset.")
    return ds
