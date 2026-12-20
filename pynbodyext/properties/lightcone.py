"""Past light cones of scalar grids in a common comoving coordinate system."""

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from scipy.optimize import brentq

from pynbodyext.calculate.study.table import StudyTable

from . import grid_rays
from ._gas import _boundaries
from .columns import _scalar
from .grid_rays import _camera, _Chords, _chords, _pixels, _point, _prepare
from .leaf_grid import _field, _trace
from .observation import _background, _distance, _positive
from .products import _reject_masked

__all__ = ["lightcone_projection", "lightcone_shells"]

_Grid = Mapping[str, Any]
_Frames = StudyTable | Mapping[int, _Grid | None] | Callable[[int], _Grid | None]


def lightcone_shells(
    redshifts: Mapping[int, float], source_redshift: float, *, cosmology: Any, redshift_edges: Any = None
) -> dict[str, Any]:
    """Assign contiguous radial shells to snapshots for an observer at z=0.

    Redshifts map nonnegative snapshot numbers to distinct epoch redshifts.
    They define the expected epochs even if a grid is missing. By default
    split at comoving distance midpoints, holding the nearest sample at
    both ends and clipping to the source. The final contributing snapshot
    can therefore be slightly beyond the source. Alternatively specify
    contiguous increasing redshift edges from zero to source, one interval
    per epoch sorted by redshift and containing that epoch.
    """
    if not isinstance(redshifts, Mapping) or not redshifts:
        raise ValueError("Provide a nonempty snapshot to redshift mapping.")
    if any(not isinstance(s, (int, np.integer)) or isinstance(s, (bool, np.timedelta64)) or s < 0 for s in redshifts):
        raise ValueError("Snapshot numbers must be nonnegative integers.")
    pairs = sorted((_scalar(z, "1", "redshift"), int(snap)) for snap, z in redshifts.items())
    zsnap = _boundaries([pair[0] for pair in pairs], "snapshot redshifts")
    if zsnap[0] < 0:
        raise ValueError("Snapshot redshifts must be nonnegative.")
    zs = _positive(source_redshift, "1", "source_redshift")
    bg = _background(cosmology)

    def distance(z: float) -> float:
        return 1000 * _distance(0, z, bg)

    end = distance(zs)
    if redshift_edges is None:
        centers = np.array([distance(z) for z in zsnap])
        mid = (centers[1:] + centers[:-1]) / 2
        inside = mid[mid < end]
        distance_edges = np.r_[0.0, inside, end]
        zedge = np.r_[0.0, [brentq(lambda z, d=d: distance(z) - d, 0, zs, xtol=1e-15) for d in inside], zs]
    else:
        _reject_masked(redshift_edges)
        raw = redshift_edges.in_units("1") if units.has_unit(redshift_edges) else redshift_edges
        zedge = _boundaries(raw, "redshift_edges").copy()
        if (
            len(zedge) != len(zsnap) + 1
            or zedge[0] != 0
            or zedge[-1] != zs
            or np.any(zsnap < zedge[:-1])
            or np.any(zsnap > zedge[1:])
        ):
            raise ValueError("Give one shell around each epoch, spanning zero to the source redshift.")
        distance_edges = np.array([distance(z) for z in zedge])
    n = len(distance_edges) - 1
    return {
        "snapshots": tuple(snap for _, snap in pairs[:n]),
        "redshifts": SimArray(zsnap[:n], "1"),
        "redshift_edges": SimArray(zedge, "1"),
        "distance_edges": SimArray(_boundaries(distance_edges, "distance"), "kpc"),
        "source_redshift": zs,
        "cosmology": {"h": bg[0], "omegaM0": bg[1], "omegaL0": 1 - bg[1]},
    }


def _sky(normal: Any, north: Any, fov: Any, resolution: Any) -> dict[str, Any]:
    axis, horizontal, vertical = _camera(normal, north)
    _reject_masked(fov)
    if units.has_unit(fov):
        fov = fov.in_units("deg")
    if isinstance(fov, str):
        fov = _scalar(fov, "deg", "fov")
    if isinstance(fov, (tuple, list)):
        fov = [_scalar(x, "deg", "fov") for x in fov]
    angles = np.asarray(fov)
    if angles.dtype.kind not in "iuf" or not np.all((angles > 0) & (angles < 180)):
        raise ValueError("Supply one or two positive field angles below 180 degrees.")
    x, y = _pixels(2 * np.tan(np.deg2rad(angles.astype(float)) / 2), resolution)
    xc, yc = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    rays = axis + xc[:, None, None] * horizontal + yc[None, :, None] * vertical
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    # Exact solid angle of a rectangular pixel in the tangent plane.
    primitive = np.arctan2(x[:, None] * y[None, :], np.sqrt(1 + x[:, None] ** 2 + y[None, :] ** 2))
    omega = np.diff(np.diff(primitive, axis=0), axis=1)
    return {
        "directions": rays,
        "normal": axis,
        "horizontal": horizontal,
        "vertical": vertical,
        "axes": ("horizontal", "vertical"),
        "edges": (SimArray(x, "1"), SimArray(y, "1")),
        "angular_edges": tuple(SimArray(np.rad2deg(np.arctan(t)), "deg") for t in (x, y)),
        "solid_angle": SimArray(omega, "sr"),
    }


def _frames(
    source: _Frames, snaps: tuple[int, ...], label: str | None
) -> Iterator[tuple[_Grid | None, Any, str | None]]:
    if isinstance(source, StudyTable):
        timeline = source.timeline
        if timeline is None or label is None:
            raise ValueError("Supply a branch StudyTable with a column label.")
        cells = {k[0]: v for k, v in timeline._cells_for_label(label).items()}
        for snap in snaps:
            cell = cells.get(snap)
            if cell is None:
                yield None, None, "missing"
            elif not cell.has_value:
                yield None, None, cell.reason or cell.status
            else:
                yield cell.value, cell.ref.as_dict() if cell.ref else None, None
    else:
        if label is not None or not (isinstance(source, Mapping) or callable(source)):
            raise ValueError("Supply a snapshot mapping or loader without a label.")
        for snap in snaps:
            grid = source(snap) if callable(source) else source.get(snap)
            yield grid, None, "missing" if grid is None else None
            del grid


def _comoving_grid(frame: _Grid, field: str, scale: float) -> dict[str, Any]:
    if "leaf_node" in frame:
        values = _field(frame, field)
        if values.ndim != 1:
            raise ValueError("Supply a scalar field per leaf.")
        grid = dict(frame)
        grid[field] = values
        for key in ("lower", "upper", "node_center"):
            grid[key] = np.asarray(frame[key].in_units("kpc")) * scale
        grid["edges"] = tuple(zip(grid["lower"], grid["upper"], strict=True))
    else:
        grid = _prepare(frame, field, ())
        grid["edges"] = tuple(e * scale for e in grid["edges"])
    return grid


def _bounds(grid: _Grid) -> np.ndarray:
    return np.array([[grid["edges"][grid["axes"].index(a)][i] for a in "xyz"] for i in (0, -1)])


def _segments(rows: list[tuple[Any, ...]], unit: Any) -> dict[str, Any]:
    columns = {}
    keys = ("ray_index", "snapshot", "cell", "tile", "leaf", "near", "far", "length", "values")
    for i, k in enumerate(keys):
        empty = np.empty((0, 3) if k in ("cell", "tile") else 0, dtype=int if i < 5 else float)
        data = np.concatenate([row[i] for row in rows]) if rows else empty
        columns[k] = data if i < 5 else SimArray(data, unit if k == "values" else "kpc")
    columns["valid"] = np.isfinite(np.asarray(columns["values"]))
    return columns


def _record(
    c: _Chords, grid: _Grid, snap: int, ray: int, lo: float, length: np.ndarray, values: np.ndarray
) -> tuple[Any, ...]:
    if "leaf_node" in grid:
        leaf = c.indices[:, 0]
        cell = np.full((len(leaf), 3), -1, dtype=np.intp)
    else:
        cell = c.indices[:, [grid["axes"].index(a) for a in "xyz"]]
        leaf = np.full(len(cell), -1, dtype=np.intp)
    tile = np.zeros_like(cell)
    if grid["periodic"]:
        lower, upper = _bounds(grid)
        tile = np.floor(((c.entry + c.exit) / 2 - lower) / (upper - lower)).astype(np.int64)
    center = lo + c.depth
    return (
        np.full(len(cell), ray),
        np.full(len(cell), snap),
        cell,
        tile,
        leaf,
        center - c.length / 2,
        center + c.length / 2,
        length,
        values,
    )


def _project_shell(
    grid: _Grid,
    data: np.ndarray,
    observer: np.ndarray,
    dirs: np.ndarray,
    lo: float,
    hi: float,
    scale: float,
    snap: int,
    rows: list[tuple[Any, ...]] | None,
    result: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    geometric, valid, integral = result
    if rows is None and "leaf_node" not in grid:
        directions = dirs.reshape(-1, 3)
        step = grid_rays._RAY_BATCH_SIZE
        for start in range(0, len(directions), step):
            batch = directions[start : start + step]
            maps = grid_rays._project_rays(grid, data, None, observer + lo * batch, observer + hi * batch, scale)
            if maps is None:
                # Retry the shell with the ordered tracer for unsupported inputs.
                for array in result:
                    array.fill(0)
                break
            geometric.flat[start : start + step] = maps["geometric_length"]
            valid.flat[start : start + step] = maps["valid_length"]
            # Uncovered shells must not contaminate a sum with other valid shells.
            integral.flat[start : start + step] = np.where(maps["valid_length"] > 0, maps["integral"], 0.0)
        else:
            return
    trace = _trace if "leaf_node" in grid else _chords
    for i, j in np.ndindex(dirs.shape[:2]):
        direction = dirs[i, j]
        c = trace(grid, observer + lo * direction, observer + hi * direction)
        if not len(c.length):
            continue
        values = data[tuple(c.indices.T)].astype(float, copy=False)
        ok = np.isfinite(values)
        length = c.length * scale
        geometric[i, j], valid[i, j], integral[i, j] = length.sum(), length[ok].sum(), length[ok] @ values[ok]
        if rows is not None:
            rows.append(_record(c, grid, snap, i * dirs.shape[1] + j, lo, length, values))


def lightcone_projection(
    snapshots: _Frames,
    redshifts: Mapping[int, float],
    source_redshift: float,
    *,
    cosmology: Any,
    normal: Any,
    fov: Any,
    resolution: Any,
    observer: Any = (0.0, 0.0, 0.0),
    north: Any = None,
    field: str = "values",
    field_unit: Any = None,
    coordinates: str = "physical",
    path: str = "comoving",
    redshift_edges: Any = None,
    label: str | None = None,
    segments: bool = False,
) -> dict[str, Any]:
    """Project a scalar through successive snapshot shells on an angular field.

    Supply a mapping or per-snapshot loader of Cartesian or LeafGrid products
    (None for missing frames), or a detached branch StudyTable and label.
    All products must share a world frame. Periodic grids repeat without
    rotation or translation and must span the same comoving box. Physical
    edges are multiplied by 1 + snapshot redshift. Use coordinates="comoving"
    for inputs already in comoving kpc. The observer is in comoving kpc.

    fov is a full angle or horizontal and vertical angles in degrees.
    Pixel centers are uniform in tangent-plane coordinates. Each ray
    extends radially to the source. Maps use horizontal, vertical order.
    Scalar values stay in the supplied physical units. The integral uses
    comoving kpc or, for path="proper", kpc scaled by the shell epoch's
    scale factor. The piecewise constant snapshots include no interpolation
    in time, photon dimming or redshift correction to the measured field.

    Missing cells, snapshots and uncovered paths lower coverage and do not
    contribute to integrals. No coverage yields NaN. An entirely missing
    series requires field_unit. Optional segments retain traversed cells
    with C-order pixel index, snapshot, xyz indices and periodic image,
    comoving near and far distances, path length and scalar value. For
    adaptive shells use the leaf index instead of cell. Unused indices are -1.
    """
    if coordinates not in ("physical", "comoving") or path not in ("proper", "comoving"):
        raise ValueError("Use physical or comoving coordinates and a proper or comoving path.")
    if not isinstance(segments, bool):
        raise ValueError("segments must be boolean.")
    out = lightcone_shells(redshifts, source_redshift, cosmology=cosmology, redshift_edges=redshift_edges)
    out.update(_sky(normal, north, fov, resolution))
    obs = _point(observer)
    z = np.asarray(out["redshifts"])
    snaps = out["snapshots"]
    chi = np.asarray(out["distance_edges"])
    factor = 1 / (1 + z) if path == "proper" else np.ones_like(z)
    requested = np.diff(chi) * factor
    shape = (len(snaps), *out["directions"].shape[:2])
    geometric, valid, integral = (np.zeros(shape) for _ in range(3))
    refs, reasons = [], []
    records: list[tuple[Any, ...]] | None = [] if segments else None
    unit = None if field_unit is None else units.Unit(field_unit)
    periodic_box = None
    for k, (frame, ref, reason) in enumerate(_frames(snapshots, snaps, label)):
        refs.append(ref)
        reasons.append(reason)
        if frame is None:
            continue
        grid = _comoving_grid(frame, field, 1 + z[k] if coordinates == "physical" else 1.0)
        if grid["periodic"]:
            bounds = _bounds(grid)
            if periodic_box is None:
                periodic_box = bounds
            elif not np.allclose(bounds, periodic_box, rtol=0, atol=1e-7 * (periodic_box[1] - periodic_box[0])):
                raise ValueError("All periodic images must share comoving box boundaries.")
        if unit is None:
            unit = grid[field].units
        values = grid[field]
        if values.units == unit and values.dtype in (np.float32, np.float64):
            data = np.asarray(values)
        else:
            data = np.asarray(values.in_units(unit), dtype=float)
        _project_shell(
            grid,
            data,
            obs,
            out["directions"],
            chi[k],
            chi[k + 1],
            factor[k],
            snaps[k],
            records,
            (geometric[k], valid[k], integral[k]),
        )
        del grid, data, values, frame
    if unit is None:
        raise ValueError("Supply field_unit when every snapshot is missing.")
    total = valid.sum(axis=0)
    summed = integral.sum(axis=0)
    summed[total == 0] = np.nan
    integral[valid == 0] = np.nan
    out.update(
        observer=SimArray(obs.copy(), "kpc"),
        field=field,
        coordinates=coordinates,
        path=path,
        refs=tuple(refs),
        reasons=tuple(reasons),
        shell_length=SimArray(requested, "kpc"),
        shell_geometric_length=SimArray(geometric, "kpc", copy=False),
        shell_valid_length=SimArray(valid, "kpc", copy=False),
        shell_coverage=SimArray(valid / requested[:, None, None], "1", copy=False),
        valid_length=SimArray(total, "kpc", copy=False),
        coverage=SimArray(total / requested.sum(), "1", copy=False),
        shell_integral=SimArray(integral, unit * units.kpc, copy=False),
        integral=SimArray(summed, unit * units.kpc, copy=False),
    )
    if records is not None:
        out["segments"] = _segments(records, unit)
    return out
