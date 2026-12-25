"""Stream fixed-bin particle statistics without retaining a global membership table."""

from collections.abc import Iterable, Iterator, Mapping
from os import PathLike
from typing import Any, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.extensions.properties.particle_chunks import (
    _DEFAULT_SIZE as _DEFAULT_SIZE,
    ChunkedProfile as ChunkedProfile,
    _Chunk as _Chunk,
    _groups as _groups,
    _names as _names,
    _native_moments as _native_moments,
    _slices as _slices,
    chunked_profile as chunked_profile,
    iter_particle_chunks as iter_particle_chunks,
)
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import physical_unit as _physical_unit

__all__ = ["ChunkedProfile", "chunked_profile", "iter_particle_chunks", "iter_hdf5_particles"]

_Path: TypeAlias = str | PathLike[str]


def _dataset(file: Any, spec: str | tuple[str, int]) -> tuple[Any, int | None]:
    if isinstance(spec, str):
        ds, component = file[spec], None
    else:
        path, component = spec
        check_integer(component, "component", minimum=0)
        ds = file[path]
        if ds.ndim != 2 or component >= ds.shape[1]:
            raise ValueError("Provide a valid component of a two-dimensional dataset.")
    if ds.ndim not in (1, 2) or ds.dtype.kind not in "iuf":
        raise ValueError("Supply real scalar or vector datasets.")
    return ds, component


def iter_hdf5_particles(
    paths: _Path | Iterable[_Path],
    datasets: Mapping[str, str | tuple[str, int]],
    *,
    field_units: Mapping[str, Any],
    chunk_size: int = _DEFAULT_SIZE,
    conversion_context: Mapping[str, float] | None = None,
) -> Iterator[_Chunk]:
    """Read only the requested datasets, sequentially from each HDF5 shard.

    Use stored columns from the same selection and snapshot. For a radial
    profile, store radii about a common centre or compute them per block
    in a consistent frame before passing the stream to ``chunked_profile``.

    Parameters
    ----------
    paths : path or iterable
        Ordered HDF5 shards.
    datasets : mapping
        Column names mapped to datasets or components.
    field_units : mapping
        Unit for each raw column.
    chunk_size : int, optional
        Row limit per block.
    conversion_context : mapping, optional
        Scale factors for conversion.

    Yields
    ------
    dict
        Each key in ``datasets`` maps to an aligned SimArray with at most
        ``chunk_size`` rows. Conversion removes a and h factors while
        preserving the remaining unit scale, e.g. 10¹⁰ Msol.

    See Also
    --------
    chunked_profile : Reduce these blocks on fixed edges in one pass.
    iter_arepo_particles : Apply AREPO format conventions.

    Notes
    -----
    An incorrect value of h rescales masses proportional to h⁻¹ across every chunk.

    Map public names to dataset paths or (path, zero-based component)
    pairs. Explicitly specify every raw unit, including '1' for a pure
    number. For cosmological units pass the common scale factors (a, h)
    of this snapshot. A shard must have matching row counts. No joins,
    derived fields, mass-table substitutions or source sorting are done.

    Examples
    --------
    Sum masses from two shards in the radial bins [0, 1) and [1, 2] kpc.
    Here h = 0.5, so one raw mass unit is 2 × 10¹⁰ Msol.

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import h5py
    >>> import numpy as np
    >>> from pynbodyext.properties import chunked_profile, iter_hdf5_particles
    >>> with TemporaryDirectory() as folder:
    ...     paths = [Path(folder) / f"part{i}.h5" for i in range(2)]
    ...     for i, path in enumerate(paths):
    ...         with h5py.File(path, "w") as shard:
    ...             shard["Radius"] = [0.25 + 0.5 * i, 1.0 + i]
    ...             shard["Masses"] = [1 + 2 * i, 2 + 2 * i]
    ...     blocks = iter_hdf5_particles(
    ...         paths,
    ...         {"r": "Radius", "mass": "Masses"},
    ...         field_units={"r": "kpc", "mass": "1e10 Msol h^-1"},
    ...         conversion_context={"h": 0.5},
    ...         chunk_size=1,
    ...     )
    ...     profile = chunked_profile(blocks, {"r": [0, 1, 2]}, fields=("mass",))
    >>> assert profile["count"].tolist() == [2, 2]
    >>> totals = profile["fields"]["mass"]["sum"].in_units("Msol")
    >>> np.testing.assert_allclose(totals, [8e10, 12e10])
    """
    import h5py

    check_integer(chunk_size, "chunk_size")
    if not datasets or field_units.keys() != datasets.keys():
        raise ValueError("Provide a unit for every requested dataset.")
    names = _names(datasets)
    conversion = {}
    for name in names:
        unit = units.Unit(field_units[name])
        target = _physical_unit(unit)
        conversion[name] = target, unit.ratio(target, **(conversion_context or {}))
    files = (paths,) if isinstance(paths, (str, PathLike)) else paths
    for path in files:
        with h5py.File(path, "r") as file:
            columns = {name: _dataset(file, datasets[name]) for name in names}
            n = len(columns[names[0]][0])
            if any(len(ds) != n for ds, _ in columns.values()):
                raise ValueError("Shard datasets must have equal row counts.")
            for part in _slices(n, chunk_size):
                chunk = {}
                for name, (ds, component) in columns.items():
                    raw = ds[part] if component is None else ds[part, component]
                    unit, scale = conversion[name]
                    values = raw if scale == 1 else np.multiply(raw, scale, dtype=float)
                    chunk[name] = SimArray(values, unit, copy=False)
                yield chunk
