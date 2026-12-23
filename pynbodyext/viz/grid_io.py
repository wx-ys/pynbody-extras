"""Stream measured mesh fields into a standard Cartesian HDF5 product."""

from __future__ import annotations

import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING, Any, cast

from pynbodyext.calculate.store import ExternalFileRef
from pynbodyext.imaging.volume._mesh_grid import _positive
from pynbodyext.properties.field_products import _names
from pynbodyext.properties.products import _blocks, _chunk_size, _layout, _size, _unit_text, _write_layout

from . import scenes

if TYPE_CHECKING:
    from typing import BinaryIO

    from pynbodyext.imaging.volume._mesh_grid import MeshGrid


def _write_blocks(
    file: Any, plan: MeshGrid, block_shape: tuple[int, ...], batch_size: int, scratch: BinaryIO | None
) -> None:
    keys = _names(tuple(plan.units))
    geometry = {
        "axes": ("x", "y", "z"),
        "edges": plan.edges,
        "periodic": plan.periodic,
        "include_rightmost": (True, True, True),
    }
    grid = _layout(geometry, keys[0])
    for key in keys[1:]:
        _layout(geometry, key)
    size = _chunk_size(block_shape, grid.shape)
    _write_layout(file, grid, geometry)
    file.attrs["product_fields"] = keys
    datasets = {}
    for key in keys:
        ds = file.create_dataset(key, shape=grid.shape, dtype="f8", chunks=size, fletcher32=True)
        ds.attrs["units"] = _unit_text(plan.units[key])
        datasets[key] = ds

    # Check coverage without a voxel mask. Exhausting the producer also runs
    # the final global mass checks before we mark the file complete.
    blocks = plan.blocks(block_shape=size, batch_size=batch_size, scratch=scratch, cache_bytes=0)
    for expected, (region, values) in zip(_blocks(grid.region(None), size), blocks, strict=True):
        if region != expected or values.keys() != datasets.keys():
            raise ValueError("Expected all grid fields in consecutive xyz blocks.")
        shape = _size(region)
        for key, data in values.items():
            if data.shape != shape:
                raise ValueError("Grid block shape does not match its region.")
            datasets[key][region] = data
    file.attrs["complete"] = True


def write_grid(
    path: str | Path,
    source: Any,
    *,
    method: str | None = None,
    field: str | None = None,
    mass: str | None = None,
    fields: Any = None,
    masses: Any = None,
    bounds: Any = None,
    name: str = "values",
    resolution: Any = None,
    edges: Any = None,
    conservative: bool | None = None,
    batch_size: int = 4096,
    block_shape: tuple[int, int, int] = (32, 32, 32),
    cache_weights: bool = True,
) -> ExternalFileRef:
    """Write a measured mesh or prepared sampler to a new, chunked HDF5 file.

    Parameters
    ----------
    path : str | Path
        Path of a new HDF5 file. Existing files are rejected.
    source : mesh or sampler
        Measured Voronoi source, prepared geometry or bound sampler.
    method : str | None, optional
        Choose 'natural_neighbor' or 'dtfe'. Omit with prepared geometry.
    field : str | None, optional
        One scalar column, defaulting to rho when no columns are specified.
    mass : str | None, optional
        Single site mass column to convert to density instead of a scalar.
    fields : str, sequence or mapping, optional
        Joint scalar selections by source name or output-to-source mapping.
    masses : str, sequence or mapping, optional
        Joint mass selections as names or output-to-source mappings.
    bounds : array_like, optional
        Optional lower and upper xyz corners in kpc for finite natural
        neighbours. Omit with DTFE or prepared geometry.
    name : str, default 'values'
        Output key for a single column. Use mappings for multiple channels.
    resolution : int or sequence, optional
        Positive number of cells per side or three counts in xyz order.
    edges : sequence, optional
        Three increasing vectors of physical edges in kpc instead of resolution.
    conservative : bool | None, optional
        Conserve per-site masses over the complete domain by default. Choose
        False to sample densities at centres on a subvolume.
    batch_size : int, default 4096
        Maximum rays or query points per batch. Use a positive integer.
    block_shape : tuple[int, int, int], default (32, 32, 32)
        Positive write-block dimensions in xyz order.
    cache_weights : bool, default True
        Use temporary disk space to avoid a second computation of conservative
        weights.

    Returns
    -------
    ExternalFileRef
        Checksummed file reference readable via HDF5Storage in its directory.

    See Also
    --------
    resample : Build an equivalent Cartesian volume in memory.

    Notes
    -----
    Field selection, kpc edges, resolution and mass conservation follow
    `viz.resample`. Blocks and file axes use xyz order. A conservative remap
    reuses sparse weights through a temporary file beside the output by
    default. Set cache_weights=False to recompute them on the second pass.
    The source mesh, per-site totals and grid axes remain in memory.

    Return a checksummed reference for HDF5Storage in the parent directory.
    Use read_fields(path) to access the same product directly. Existing paths
    are never replaced. Atomic publication requires hard links on POSIX.

    Use the full source domain for conservative mass remapping. Scalar values at
    cell centres are point samples. Block dimensions affect memory use and disk
    access.

    Examples
    --------
    Let mesh be a periodic measured mesh with a constant 40 K temp column and
    tmp_path an empty directory.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> ref = viz.write_grid(tmp_path / "grid.h5", mesh, method="dtfe", field="temp", resolution=3)
    >>> m = viz.HDF5Storage(tmp_path).read(ref)
    >>> assert np.allclose(m["values"], 40) and m.axes == tuple("xyz")
    """
    import h5py

    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if not isinstance(cache_weights, bool):
        raise TypeError("cache_weights must be a Boolean.")
    if not isinstance(block_shape, (tuple, list)) or len(block_shape) != 3:
        raise ValueError("Use three lengths in xyz order for block_shape.")
    block = tuple(map(_positive, block_shape))
    batch_size = _positive(batch_size)
    model = scenes._grid_model(
        source, method=method, field=field, mass=mass, fields=fields, masses=masses, bounds=bounds, name=name
    )
    plan = model.grid(resolution=resolution, edges=edges, conservative=conservative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".grid-", dir=path.parent) as staging:
        draft = Path(staging) / "fields.h5"
        with h5py.File(draft, "x") as file, TemporaryFile(dir=staging) if cache_weights else nullcontext() as scratch:
            # On Windows TemporaryFile wraps a binary stream in a file proxy.
            _write_blocks(file, plan, block, batch_size, cast("BinaryIO | None", scratch))
        with draft.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        ref = ExternalFileRef(str(path), "application/x-hdf5", draft.stat().st_size, digest)
        # An intervening writer must still win. POSIX rename can overwrite.
        if os.name == "nt":
            draft.rename(path)
        else:
            path.hardlink_to(draft)
    return ref
