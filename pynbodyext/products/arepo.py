"""Read physical particle columns from split cosmological AREPO snapshots."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.snapshots.arepo import FORMATION_FIELD, ArepoFiles, particle_type
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units, scaled_values

from ._chunks import _DEFAULT_SIZE, _names, _slices

__all__ = ["ArepoSnapshot", "inspect_arepo", "iter_arepo_particles"]


@dataclass(frozen=True)
class ArepoSnapshot:
    """Header totals by PartType and the requested physical field schema.

    Attributes
    ----------
    paths : tuple of Path
        Snapshot shards in read order.
    counts : tuple of int
        Aggregate raw particle counts by PartType.
    a : float
        Snapshot scale factor.
    h : float
        Dimensionless Hubble parameter.
    boxsize_kpc : float
        Physical periodic box side in kpc.
    fields : tuple of str
        Requested native field names.
    units : mapping
        Output unit for each field.
    scales : mapping
        Multipliers converting native numbers to physical values.
    shapes : mapping
        Per-particle dimensions of each field.
    dtypes : mapping
        Column data types before scale multiplication.
    constant_mass_msol : float or None
        Common particle mass in Msol if supplied by the header mass table.
    particle_type : int
        Raw PartType of the requested rows.
    sample : str or None
        Explicit formation cut on type 4, if requested.

    See Also
    --------
    inspect_arepo : Validate a snapshot schema across shards.
    iter_arepo_particles : Read selected rows in physical units.

    Notes
    -----
    For a box length L in comoving kpc/h, the physical side is L a/h. Converted coordinates from
    the particle iterator already include this scale.

    Counts precede region and formation-time cuts. Shapes omit the row
    axis. The physical scales multiply the raw values in every shard.

    Examples
    --------
    Use a file snapshot with a = 0.25, h = 0.5 and a box of 20 comoving kpc/h.

    >>> from pynbodyext.properties import inspect_arepo
    >>> info = inspect_arepo(snapshot, fields=("Coordinates",))
    >>> assert info.boxsize_kpc == 20 * info.a / info.h == 10
    """

    paths: tuple[Path, ...]
    counts: tuple[int, ...]
    a: float
    h: float
    boxsize_kpc: float
    fields: tuple[str, ...]
    units: Mapping[str, Any]
    scales: Mapping[str, float]
    shapes: Mapping[str, tuple[int, ...]]
    dtypes: Mapping[str, np.dtype]
    constant_mass_msol: float | None
    particle_type: int
    sample: str | None


def _describe(
    source: ArepoFiles,
    family: str | int,
    fields: tuple[str, ...],
    field_units: Mapping[str, Any] | None,
    sample: str | None,
) -> tuple[ArepoSnapshot, dict[str, str]]:
    if not fields or any("/" in name for name in fields):
        raise ValueError("Request distinct AREPO field names.")
    specs, schema, standard = source.inspect(family, fields, field_units or {}, sample)
    header = source.header
    info = ArepoSnapshot(
        source.paths,
        header.counts,
        header.a,
        header.h,
        source.boxsize_kpc,
        fields,
        MappingProxyType({k: specs[standard[k]].target for k in fields}),
        MappingProxyType({k: specs[standard[k]].scale(header) for k in fields}),
        MappingProxyType({k: schema[standard[k]].shape for k in fields}),
        MappingProxyType({k: schema[standard[k]].dtype for k in fields}),
        source.constant_mass_msol(family),
        particle_type(family),
        sample,
    )
    return info, standard


def inspect_arepo(
    path: str | Path,
    *,
    family: str | int = "gas",
    sample: str | None = None,
    fields: Sequence[str],
    field_units: Mapping[str, Any] | None = None,
) -> ArepoSnapshot:
    """Check all shards and requested field metadata without reading particle columns.

    Parameters
    ----------
    path : path-like
        Cosmological HDF5 snapshot, shard or snapshot directory.
    family : str or int
        Raw PartType index or its AREPO name. The default is gas.
    sample : str, optional
        For type 4 only, select formed_stars (positive formation factor)
        or wind (nonpositive) under the TNG convention. Omit for all rows.
    fields : sequence of str
        Dataset names relative to the family group.
    field_units : mapping, optional
        Explicit raw units for additional fields including cosmological factors.

    Returns
    -------
    ArepoSnapshot
        Ordered shard paths, header totals, a and h, box size in kpc, and per-field unit, shape,
        dtype and scale metadata. Totals precede region and wind cuts.

    See Also
    --------
    iter_arepo_particles : Stream converted particle rows after checking the schema.

    Notes
    -----
    The physical coordinate multiplier includes a/h for comoving lengths expressed per h. A
    header mass can supply a constant family mass when particle masses are absent.

    Use a single cosmological snapshot file, any numbered shard, or its
    directory. Use the TNG six-family layout and standard AREPO scaling.
    Known AREPO columns use pynbody's format aliases and retain the requested
    output spelling. Specify raw units including any powers of a and h for
    additional scalar or vector columns. Built-in units cannot be overridden.

    Examples
    --------
    Use a local snapshot path with four gas rows, a = 0.25, h = 0.5
    and a 20 comoving kpc/h box.

    >>> from pynbodyext.properties import inspect_arepo
    >>> meta = inspect_arepo(snapshot, fields=("Coordinates", "Masses"))
    >>> assert meta.counts[0] == 4 and meta.shapes["Coordinates"] == (3,)
    >>> assert meta.boxsize_kpc == 10
    """
    with closing(ArepoFiles(path, streaming=True)) as source:
        info, _ = _describe(source, family, _names(fields), field_units, sample)
        return info


def _region(center: Any, radius: Any, width: Any) -> tuple[np.ndarray, np.ndarray | float] | None:
    if center is radius is width is None:
        return None
    if center is None or (radius is None) == (width is None):
        raise ValueError("Supply center with exactly one of radius or width.")
    origin = lengths_in_kpc(center)
    if origin.shape != (3,):
        raise ValueError("Supply a physical 3D center.")
    if radius is not None:
        limit: np.ndarray | float = scalar_in_units(radius, "kpc", "radius")
    else:
        sides = lengths_in_kpc(width) if np.ndim(width) else np.full(3, scalar_in_units(width, "kpc", "width"))
        if sides.shape != (3,):
            raise ValueError("Supply a scalar or three full box widths.")
        limit = sides / 2
    if np.any(np.asarray(limit) <= 0):
        raise ValueError("Region lengths must be positive.")
    return origin, limit


def _select(
    group: Any, rows: slice, info: ArepoSnapshot, region: tuple[np.ndarray, np.ndarray | float] | None, periodic: bool
) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    cache = {}
    keep = None
    if region is not None:
        origin, limit = region
        xyz = np.asarray(scaled_values(group["Coordinates"][rows], info.scales["Coordinates"]), dtype=float)
        if not np.isfinite(xyz).all():
            raise ValueError("Coordinates must be finite.")
        cache["Coordinates"] = xyz
        delta = minimum_image(xyz - origin, info.boxsize_kpc if periodic else None)
        if isinstance(limit, float):
            keep = np.linalg.norm(delta, axis=1) < limit
        else:
            # Use the negative image at exactly half a period so a full
            # width half-open interval includes every center once.
            if periodic:
                delta[delta == info.boxsize_kpc / 2] = -info.boxsize_kpc / 2
            keep = np.all((delta >= -limit) & (delta < limit), axis=1)
    if info.sample is not None and (keep is None or keep.any()):
        time = group[FORMATION_FIELD][rows]
        if not np.isfinite(time if keep is None else time[keep]).all():
            raise ValueError("Require finite stellar formation times.")
        match = time > 0 if info.sample == "formed_stars" else time <= 0
        keep = match if keep is None else keep & match
        cache[FORMATION_FIELD] = time
    return keep, cache


def iter_arepo_particles(
    path: str | Path,
    *,
    family: str | int = "gas",
    sample: str | None = None,
    fields: Sequence[str],
    field_units: Mapping[str, Any] | None = None,
    center: Any = None,
    radius: Any = None,
    width: Any = None,
    periodic: bool = True,
    chunk_size: int = _DEFAULT_SIZE,
) -> Iterator[dict[str, SimArray]]:
    """Stream requested physical columns in shard and source order.

    Parameters
    ----------
    path : str or Path
        Snapshot file or shard directory.
    family : str or int, optional
        Raw PartType index or its AREPO name. The default is gas.
    sample : str, optional
        For type 4 only, select formed_stars (positive formation factor)
        or wind (nonpositive) under the TNG convention. Omit for all rows.
    fields : sequence of str
        Native dataset names.
    field_units : mapping, optional
        Explicit raw field units.
    center : array-like, optional
        Origin of spatial cut.
    radius : scalar, optional
        Sphere radius.
    width : scalar or array-like, optional
        Box side lengths.
    periodic : bool, optional
        Use minimum-image offsets.
    chunk_size : int, optional
        Maximum source rows per read.

    Yields
    ------
    dict
        Selected physical columns by field name.

    See Also
    --------
    inspect_arepo : Check source schema before streaming.

    Notes
    -----
    Region membership uses centers, so cells partially intersecting a region can be excluded.

    Use gas, dm, lowres, tracer, star, bh or a raw PartType number.
    The dm alias selects type 1 alone. Type 3 can contain material particles
    or tracers. Both star and raw type 4 include winds by default.
    Bare lengths are physical kpc. Regions select particle centers with
    r < radius or -width/2 <= offset < width/2, using the nearest periodic
    image by default. Positions retain the absolute simulation frame.
    An empty cut yields one zero-row block with the requested schema.

    Examples
    --------
    Use an AREPO file snapshot with gas at x = 9.5, 0, 1.5, 6 kpc on
    the x axis of a periodic 10 kpc box.

    >>> from pynbodyext.properties import iter_arepo_particles
    >>> (block,) = iter_arepo_particles(snapshot, fields=("Coordinates",), center=[0, 0, 0], radius=1)
    >>> assert block["Coordinates"][:, 0].tolist() == [9.5, 0.0]
    """
    size = as_integer(chunk_size, "chunk_size")
    if not isinstance(periodic, bool):
        raise ValueError("periodic must be a boolean.")
    region = _region(center, radius, width)
    names = _names(fields)
    if not names:
        raise ValueError("Request at least one AREPO field.")
    keys = (*names, "Coordinates") if region is not None and "Coordinates" not in names else names
    with closing(ArepoFiles(path, streaming=True)) as source:
        info, standard = _describe(source, family, keys, field_units, sample)
        found = False
        for n, columns in source.sources(family, standard):
            for rows in _slices(n, size):
                keep, cache = _select(columns, rows, info, region, periodic)
                count = rows.stop - rows.start if keep is None else int(np.count_nonzero(keep))
                if not count:
                    continue
                block = {}
                for key in names:
                    column = standard[key]
                    if column == "Masses" and info.constant_mass_msol is not None:
                        values = np.full(count, info.constant_mass_msol)
                    else:
                        values = cache[column] if column in cache else columns[column][rows]
                        if keep is not None and count != len(keep):
                            values = values[keep]
                        if column not in cache:
                            values = scaled_values(values, info.scales[key])
                    block[key] = SimArray(values, info.units[key], copy=False)
                found = True
                yield block
    if not found:
        for_empty = {
            k: float if info.scales[k] != 1 or (k == "Coordinates" and region is not None) else info.dtypes[k]
            for k in names
        }
        yield {k: SimArray(np.empty((0, *info.shapes[k]), dtype=for_empty[k]), info.units[k]) for k in names}
