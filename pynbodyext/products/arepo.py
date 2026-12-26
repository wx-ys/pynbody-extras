"""Read physical particle columns from split cosmological AREPO snapshots."""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import lengths_in_kpc, physical_unit, scalar_in_units

__all__ = ["ArepoSnapshot", "inspect_arepo", "iter_arepo_particles"]

_FAMILIES = {"gas": 0, "dm": 1, "lowres": 2, "tracer": 3, "star": 4, "wind": 4, "bh": 5}
_IDS = {"ParticleIDs", "ParentID", "TracerID"}
_FORMATION = "GFM_StellarFormationTime"
_VECTORS = {"Coordinates", "CenterOfMass", "Velocities"}
_MASS = {"Masses", "HighResGasMass", "GFM_InitialMass"}
_DIMENSIONLESS = {
    *_IDS,
    _FORMATION,
    "ElectronAbundance",
    "NeutralHydrogenAbundance",
    "GFM_Metallicity",
    "GFM_Metals",
    "Machnumber",
}
_BUILTINS = _MASS | _DIMENSIONLESS | _VECTORS | {"Density", "InternalEnergy", "StarFormationRate"}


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


def _files(path: Path) -> tuple[Path, ...]:
    """Discover consecutive numbered shards of one snapshot."""
    if not path.is_dir() and not path.is_file():
        raise FileNotFoundError(path)
    if path.is_dir():
        files = [p for p in path.iterdir() if p.is_file() and p.suffix in (".hdf5", ".h5")]
        if not files:
            raise ValueError("No AREPO snapshot in this directory.")
        parts = _files(files[0])
        if len(parts) != len(files):
            raise ValueError("Choose one AREPO snapshot from this directory.")
        return parts
    root, dot, index = path.stem.rpartition(".")
    if not dot or not index.isdecimal():
        return (path,)
    pattern = re.compile(re.escape(root) + r"\.(\d+)" + re.escape(path.suffix))
    numbered = sorted((int(m[1]), p) for p in path.parent.iterdir() if (m := pattern.fullmatch(p.name)) and p.is_file())
    if [i for i, _ in numbered] != list(range(len(numbered))):
        raise ValueError("Expected consecutive AREPO snapshot parts starting at zero.")
    return tuple(p for _, p in numbered)


def _numbers(attrs: Any, key: str, *, vector: bool = False, integer: bool = False) -> np.ndarray:
    arr = np.asarray(attrs.get(key))
    if (
        arr.shape != ((6,) if vector else ())
        or arr.dtype.kind not in ("iu" if integer else "iuf")
        or not np.isfinite(arr).all()
        or np.any(arr < 0)
    ):
        raise ValueError(f"Missing or invalid AREPO header {key}.")
    return arr


@dataclass(frozen=True)
class _Header:
    counts: tuple[int, ...]
    masses: tuple[float, ...]
    a: float
    h: float
    box: float
    length: float
    mass: float
    velocity: float


def _header(f: Any, parts: int) -> tuple[_Header, tuple[int, ...]]:
    if "Header" not in f:
        raise ValueError("Missing AREPO Header.")
    attrs = f["Header"].attrs
    params = f["Parameters"].attrs if "Parameters" in f else {}
    if params.get("ComovingIntegrationOn", 1) != 1 or attrs.get("ComovingIntegrationOn", 1) != 1:
        raise ValueError("Only cosmological AREPO snapshots are supported.")
    if int(_numbers(attrs, "NumFilesPerSnapshot", integer=True)) != parts:
        raise ValueError("NumFilesPerSnapshot disagrees with the number of AREPO parts.")
    total = _numbers(attrs, "NumPart_Total", vector=True, integer=True)
    high = (
        _numbers(attrs, "NumPart_Total_HighWord", vector=True, integer=True)
        if "NumPart_Total_HighWord" in attrs
        else (0,) * 6
    )
    counts = tuple(int(lo) + (int(hi) << 32) for lo, hi in zip(total, high, strict=True))
    local = tuple(map(int, _numbers(attrs, "NumPart_ThisFile", vector=True, integer=True)))
    masses = tuple(map(float, _numbers(attrs, "MassTable", vector=True)))

    def positive(key: str) -> float:
        value = float(_numbers(attrs if key in attrs else params, key))
        if value <= 0:
            raise ValueError(f"Expected positive AREPO {key}.")
        return value

    # Use AREPO's rounded reference constants to retain exactly 10^10
    # solar masses per h for a conventional TNG code mass.
    length = positive("UnitLength_in_cm") / 3.085678e21
    mass = positive("UnitMass_in_g") / 1.989e33
    velocity = positive("UnitVelocity_in_cm_per_s") / 1e5
    return _Header(
        counts, masses, positive("Time"), positive("HubbleParam"), positive("BoxSize"), length, mass, velocity
    ), local


@dataclass(frozen=True)
class _Column:
    unit: Any
    scale: float
    a: float
    h: float
    dimensions: tuple[int, int, int] | None = None
    cgs: float | None = None

    def validate(self, ds: Any, name: str) -> None:
        expected = {"a_scaling": self.a, "h_scaling": self.h}
        if self.dimensions is not None:
            expected["length_scaling"], expected["mass_scaling"], expected["velocity_scaling"] = self.dimensions
        if self.cgs is not None:
            expected["to_cgs"] = self.cgs
        for key, value in expected.items():
            if key in ds.attrs and not np.isclose(ds.attrs[key], value, atol=0, rtol=1e-6):
                raise ValueError(f"Inconsistent {key} for {name}.")


def _unit(header: _Header, name: str, extra: Mapping[str, Any]) -> _Column:
    """Resolve the AREPO unit convention once per requested field."""
    if name in _DIMENSIONLESS:
        return _Column(units.Unit("1"), 1, 0, 0, (0, 0, 0))
    if name in _BUILTINS:
        length, mass, speed = header.length, header.mass, header.velocity
        key = "Masses" if name in _MASS else "Coordinates" if name == "CenterOfMass" else name
        target, factor, a, h, dimensions, cgs = {
            "Masses": ("Msol", mass, 0, -1, (0, 1, 0), 1.989e33),
            "Coordinates": ("kpc", length, 1, -1, (1, 0, 0), 3.085678e21),
            "Velocities": ("km s^-1", speed, 0.5, 0, (0, 0, 1), 1e5),
            "Density": ("Msol kpc^-3", mass / length**3, -3, 2, (-3, 1, 0), 1.989e33 / 3.085678e21**3),
            "InternalEnergy": ("km^2 s^-2", speed**2, 0, 0, (0, 0, 2), 1e10),
            "StarFormationRate": ("Msol yr^-1", 1, 0, 0, (-1, 1, 1), 1.989e33 / 31557600),
        }[key]
        return _Column(units.Unit(target), factor * header.a**a * header.h**h, a, h, dimensions, factor * cgs)
    if name not in extra:
        raise ValueError(f"Supply the original unit for {name} in field_units.")
    raw = units.Unit(extra[name])
    target = physical_unit(raw)
    a, h = raw.dimensional_project(["a", "h", "m", "kg", "s", "K", "aform", "rad"])[:2]
    return _Column(target, raw.ratio(target, a=header.a, h=header.h), float(a), float(h))


def _schema(ds: Any, name: str, count: int, column: _Column) -> tuple[tuple[int, ...], np.dtype]:
    shape = getattr(ds, "shape", None)
    if (
        not shape
        or shape[0] != count
        or len(shape) > 2
        or (len(shape) == 2 and not shape[1])
        or ds.dtype.kind not in ("iu" if name in _IDS else "iuf")
    ):
        raise ValueError(f"Invalid AREPO shape or dtype for {name}.")
    if name in _VECTORS and shape[1:] != (3,):
        raise ValueError(f"Expected three components for {name}.")
    if name in _BUILTINS - _VECTORS - {"GFM_Metals"} and len(shape) != 1:
        raise ValueError(f"Expected scalar AREPO field {name}.")
    column.validate(ds, name)
    return shape[1:], ds.dtype


def _type(family: str | int) -> int:
    value = _FAMILIES.get(family, -1) if isinstance(family, str) else family
    check_integer(value, "family", minimum=0)
    if value >= 6:
        raise ValueError("Choose a valid AREPO family or an integer from 0 to 5.")
    return int(value)


def _names(fields: Sequence[str]) -> tuple[str, ...]:
    names = tuple(fields)
    if (
        isinstance(fields, str)
        or not names
        or any(not isinstance(k, str) or not k.strip() or "/" in k for k in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Request distinct AREPO field names.")
    return names


def inspect_arepo(
    path: str | Path, *, family: str | int = "gas", fields: Sequence[str], field_units: Mapping[str, Any] | None = None
) -> ArepoSnapshot:
    """Check all shards and requested field metadata without reading particle columns.

    Parameters
    ----------
    path : path-like
        Cosmological HDF5 snapshot, shard or snapshot directory.
    family : str or int
        Particle family name, default gas, or PartType index.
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
    For additional scalar or vector columns specify the raw units including
    any powers of a and h. Built-in units cannot be overridden.

    Examples
    --------
    Use a local snapshot path with four gas rows, a = 0.25, h = 0.5
    and a 20 comoving kpc/h box.

    >>> from pynbodyext.properties import inspect_arepo
    >>> meta = inspect_arepo(snapshot, fields=("Coordinates", "Masses"))
    >>> assert meta.counts[0] == 4 and meta.shapes["Coordinates"] == (3,)
    >>> assert meta.boxsize_kpc == 10
    """
    import h5py

    paths = _files(Path(path))
    ptype = _type(family)
    names = _names(fields)
    if ptype == 3 and set(names) - {"TracerID", "ParentID"}:
        raise ValueError("A tracer supports only TracerID and ParentID.")
    extra = field_units or {}
    if set(extra) - set(names) or set(extra) & _BUILTINS:
        raise ValueError("Supply field_units only for additional requested columns.")
    keys = tuple(dict.fromkeys((*names, _FORMATION))) if family in ("star", "wind") else names
    total = [0] * 6
    header = None
    schema: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    for file in paths:
        with h5py.File(file, "r") as f:
            current, local = _header(f, len(paths))
            if header is None:
                header = current
                specs = {k: _unit(header, k, extra) for k in keys}
            elif header != current:
                raise ValueError(f"Inconsistent AREPO headers in {file}.")
            for i, n in enumerate(local):
                total[i] += n
            for k in keys:
                field = f"PartType{ptype}/{k}"
                if not local[ptype] and field not in f:
                    continue
                signature: tuple[tuple[int, ...], np.dtype]
                if k == "Masses" and header.masses[ptype]:
                    if field in f:
                        raise ValueError(f"Ambiguous MassTable and Masses in {file}.")
                    signature = ((), np.dtype(float))
                elif field not in f:
                    raise ValueError(f"Missing {field} in {file}.")
                else:
                    signature = _schema(f[field], k, local[ptype], specs[k])
                if schema.setdefault(k, signature) != signature:
                    raise ValueError(f"Inconsistent shape or dtype for {field} in {file}.")
    if header is None or tuple(total) != header.counts:
        raise ValueError("Aggregate particle counts disagree with NumPart_Total.")
    if not header.counts[ptype]:
        raise ValueError(f"Empty AREPO family {family!r} has no particle schema.")
    a, h = header.a, header.h
    mass = header.masses[ptype] if ptype != 3 else 0.0
    return ArepoSnapshot(
        paths,
        header.counts,
        a,
        h,
        header.box * header.length * a / h,
        names,
        MappingProxyType({k: specs[k].unit for k in names}),
        MappingProxyType({k: specs[k].scale for k in names}),
        MappingProxyType({k: schema[k][0] for k in names}),
        MappingProxyType({k: schema[k][1] for k in names}),
        mass * header.mass / h if mass else None,
    )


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
    group: Any,
    rows: slice,
    family: str | int,
    info: ArepoSnapshot,
    region: tuple[np.ndarray, np.ndarray | float] | None,
    periodic: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    cache = {}
    keep = np.ones(rows.stop - rows.start, dtype=bool)
    if region is not None:
        origin, limit = region
        xyz = np.multiply(group["Coordinates"][rows], info.scales["Coordinates"], dtype=float)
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
    if family in ("star", "wind") and keep.any():
        time = group[_FORMATION][rows]
        if not np.isfinite(time[keep]).all():
            raise ValueError("Require finite stellar formation times.")
        keep &= time > 0 if family == "star" else time <= 0
        cache[_FORMATION] = time
    return keep, cache


def iter_arepo_particles(
    path: str | Path,
    *,
    family: str | int = "gas",
    fields: Sequence[str],
    field_units: Mapping[str, Any] | None = None,
    center: Any = None,
    radius: Any = None,
    width: Any = None,
    periodic: bool = True,
    chunk_size: int = 65536,
) -> Iterator[dict[str, SimArray]]:
    """Stream requested physical columns in shard and source order.

    Parameters
    ----------
    path : str or Path
        Snapshot file or shard directory.
    family : str or int, optional
        Particle type or family.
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

    Use gas, dm, lowres, tracer, star, wind, bh or a raw PartType number.
    Positive formation times select stars. Raw type 4 includes winds.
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
    import h5py

    check_integer(chunk_size, "chunk_size")
    if not isinstance(periodic, bool):
        raise ValueError("periodic must be a boolean.")
    region = _region(center, radius, width)
    names = _names(fields)
    keys = (*names, "Coordinates") if region is not None and "Coordinates" not in names else names
    info = inspect_arepo(path, family=family, fields=keys, field_units=field_units)
    ptype = _type(family)
    found = False
    for file in info.paths:
        with h5py.File(file, "r") as f:
            n = int(f["Header"].attrs["NumPart_ThisFile"][ptype])
            for start in range(0, n, chunk_size):
                rows = slice(start, min(n, start + int(chunk_size)))
                group = f.get(f"PartType{ptype}")  # Constant masses may reside entirely in the header.
                keep, cache = _select(group, rows, family, info, region, periodic)
                if not keep.any():
                    continue
                block = {}
                for key in names:
                    if key in cache:
                        values = cache[key][keep]
                    elif key == "Masses" and info.constant_mass_msol is not None:
                        values = np.full(keep.sum(), info.constant_mass_msol)
                    else:
                        values = group[key][rows][keep]
                        if info.scales[key] != 1:
                            values = np.multiply(values, info.scales[key], dtype=float)
                    block[key] = SimArray(values, info.units[key], copy=False)
                found = True
                yield block
    if not found:
        yield {
            k: SimArray(
                np.empty((0, *info.shapes[k]), dtype=float if info.scales[k] != 1 or (k == "Coordinates" and region is not None) else info.dtypes[k]), info.units[k]
            )
            for k in names
        }
