"""Common physical field sampling and recipe parameters on filament sections."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.extensions._shared.magnetism import _GAUSS
from pynbodyext.extensions._shared.parameters import _field_keys
from pynbodyext.extensions.postprocessors._surface_transport import _SPEED
from pynbodyext.imaging.image import ImageData
from pynbodyext.kernels._filament_sections import _ownership, _sections
from pynbodyext.kernels.filaments import _axes, _Graph, _length
from pynbodyext.kernels.grids import sample_grid
from pynbodyext.kernels.surfaces import _face_samples
from pynbodyext.kernels.values import _unit
from pynbodyext.products._layout import _layout
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import (
    array_unit_context,
    array_unit_source,
    lengths_in_kpc,
    physical_unit,
    scalar_in_units,
    scaled_values,
)


def _image_grid(image: ImageData, field: str) -> dict[str, Any]:
    if image.x_edges is None or image.y_edges is None or image.x_units is None or image.y_units is None:
        raise ValueError("Give both image axes physical spatial edges and length units.")
    ctx = image.conversion_context
    edges = tuple(
        scaled_values(np.asarray(edge), units.Unit(unit).ratio("kpc", **ctx))
        for edge, unit in ((image.x_edges, image.x_units), (image.y_edges, image.y_units))
    )
    src = units.Unit(image.units) if image.units is not None else units.Unit("1")
    dest = physical_unit(src)
    values = scaled_values(np.asarray(image.data.T), src.ratio(dest, **ctx))
    return {"axes": ("x", "y"), "edges": edges, field: SimArray(values, dest)}


def _field_context(source: Any, key: str) -> dict[str, float]:
    """Convert scalar cuts at the epoch of the field, before detaching pixel units."""
    if isinstance(source, ImageData):
        return dict(source.conversion_context)
    context: dict[str, float] = {}
    column = source.get(key) if isinstance(source, Mapping) else source
    array_unit_context(column, context)
    return context


def _cut_context(measured: dict[str, float], supplied: Mapping[str, float] | None) -> dict[str, float]:
    """Keep explicit scalar calibration separate from each grid's own units."""
    if supplied is not None:
        if not isinstance(supplied, Mapping) or set(supplied).difference(("a", "h")):
            raise ValueError("cut_context accepts a mapping of a and h.")
        for key, raw in supplied.items():
            number = scalar_in_units(raw, "1", key)
            if number <= 0:
                raise ValueError("Conversion factors must be positive.")
            if measured.setdefault(key, number) != number:
                raise ValueError(f"Conflicting conversion context for {key!r}.")
    return measured


def _snapshot_cuts(plan: Any, *names: str) -> None:
    """Detach static scalars while retaining their calibration in the recipe key."""
    context = _cut_context({}, plan.cut_context)
    for name in names:
        v = getattr(plan, name)
        if not isinstance(v, np.ndarray):
            continue
        if np.ma.is_masked(v):
            raise ValueError(f"{name} cannot be masked.")
        source = array_unit_context(v, context)
        value = np.array(v, copy=True)
        if units.has_unit(source):
            value = SimArray(value, source.units)
        value.flags.writeable = False
        setattr(plan, name, value)
        record_init_value(plan, name, value)
    plan.cut_context = context or None
    record_init_value(plan, "cut_context", plan.cut_context)


def _spatial(grid: Mapping[str, Any], field: str) -> tuple[tuple[str, ...], Any]:
    names = grid.get("axes")
    if "velocity_edges" in grid or (names is None and "cube" in grid):
        raise ValueError("Select a spatial 2-D channel or moment from PPV first.")
    if names is not None:
        _axes(names)
    elif "x_axis" not in grid:
        raise ValueError("Supply a grid with named spatial axes and edges.")
    layout = _layout(grid, field)
    return _axes(layout.axes), layout


def _inputs(value: Any, names: Sequence[str] | None, *, transport: bool = False) -> Mapping[str, Any]:
    """Interpret combined calculator values without registering global output names."""
    if isinstance(value, Mapping):
        if names is not None:
            raise ValueError("input_names applies only to combined (&) source values.")
        inputs = value
    elif isinstance(value, tuple):
        if names is None and len(value) in (2, 3):
            names = ("skeleton", "density", "velocity")[: len(value)]
        if names is None or len(names) != len(value):
            raise ValueError("Give one input_names entry per combined source value.")
        inputs = dict(zip(names, value, strict=True))
    else:
        raise ValueError("Supply a named pipeline or combine skeleton and fields with &.")
    required = ("skeleton", "density", "velocity") if transport else ("skeleton",)
    for field in required:
        if inputs.get(field) is None:
            raise ValueError(f"Required input {field!r} is missing.")
    if transport and set(inputs).difference(required, ("surface_velocity", "magnetic_field")):
        raise ValueError(
            "Transport inputs must be skeleton, density, velocity and optional surface_velocity or magnetic_field."
        )
    return inputs


def _settings(plan: Any) -> None:
    """Snapshot mutable static choices in physical coordinates."""
    if plan.input_names is not None:
        names = tuple(plan.input_names)
        if (
            any(not isinstance(k, str) or not k.strip() for k in names)
            or "skeleton" not in names
            or len(set(names)) != len(names)
        ):
            raise ValueError("input_names must be distinct field names including skeleton.")
        plan.input_names = names
        record_init_value(plan, "input_names", names)
    plan.branch = as_integer(plan.branch, "branch", 0)
    plan.azimuths = as_integer(plan.azimuths, "azimuths", 4)
    plan.smoothing = _length(plan.smoothing, "smoothing", zero=True)
    if plan.spacing is not None:
        plan.spacing = _length(plan.spacing, "spacing")
    if plan.field_keys is not None:
        plan.field_keys = dict(plan.field_keys)
    for name in ("branch", "azimuths", "spacing", "smoothing", "field_keys"):
        record_init_value(plan, name, getattr(plan, name))


def _check_keys(keys: Mapping[str, str] | None, fields: Mapping[str, Any]) -> Mapping[str, str]:
    return _field_keys(keys, {name: src for name, src in fields.items() if src is not None})


def _sample(
    g: _Graph,
    points: np.ndarray,
    source: Any,
    key: str,
    *,
    target: str | None = None,
    vector: bool = False,
    density: bool = False,
    rows: slice | None = None,
) -> SimArray:
    """Sample a Cartesian product in its native axis order, retaining field units."""
    shape = points.shape[:-1]
    axes = tuple(g["axes"])
    if not isinstance(source, Mapping):
        tail = (len(axes),) if vector else ()
        if target is None:
            owner = array_unit_source(source)
            if np.ndim(source) == 0 and not units.has_unit(owner):
                source = SimArray(np.nan if np.ma.is_masked(source) else source, "1")
            target = physical_unit(_unit(owner))
        array = _face_samples(source, key, SimArray(points.reshape(-1, len(axes)), "kpc"), tail, target, rows=rows)
        if density and np.any(np.asarray(array) < 0):
            raise ValueError("Density must be nonnegative.")
        return array.reshape(shape + tail)
    names, layout = _spatial(source, key)
    if names != axes:
        raise ValueError("Use the same physical spatial axes for fields and skeleton.")
    periodic = source.get("periodic", False)
    if not isinstance(periodic, (bool, np.bool_)) or bool(periodic) != g["periodic"]:
        raise ValueError("Grid and skeleton periodicity must agree.")
    if periodic:
        periods = [float(e[-1] - e[0]) for e in layout.edges]
        if not np.allclose(
            [periods[layout.axes.index(a)] for a in axes], lengths_in_kpc(g["boxsize"]), rtol=1e-10, atol=0
        ):
            raise ValueError("Periodic fields must match the skeleton box.")
    col = source[key]
    context: dict[str, float] = {}
    array_source = array_unit_context(col, context)
    unit = _unit(array_source)
    if target is not None and not units.has_unit(array_source):
        raise ValueError(f"Supply physical units for {key}.")
    coords = points[..., [axes.index(a) for a in layout.axes]]
    v = sample_grid({**source, "edges": layout.edges, "axes": layout.axes}, coords, key)
    raw = np.asarray(v)
    if vector:
        if raw.shape == shape + (3,) and len(axes) == 2:
            raw = raw[..., [("x", "y", "z").index(a) for a in axes]]
        if raw.shape != shape + (len(axes),):
            raise ValueError(f"Expected a Cartesian vector field for {key}.")
    elif target is not None and raw.shape != shape:
        raise ValueError(f"Expected a scalar field for {key}.")
    dest = target if target is not None else physical_unit(unit)
    return SimArray(scaled_values(raw, unit.ratio(dest, **context)), dest)


_MAX_SECTION_NODES = 32768


class _Section(NamedTuple):
    """One contiguous set of stations, sampled in the global branch frame."""

    frame: _Graph
    positions: np.ndarray
    radial: np.ndarray
    owned: np.ndarray
    values: dict[str, SimArray]


def _section_blocks(
    skeleton: _Graph,
    frame: _Graph,
    radii: np.ndarray,
    azimuths: int,
    overlap: str,
    sources: Mapping[str, Any],
    keys: Mapping[str, str],
    *,
    transport: bool = False,
) -> Iterator[_Section]:
    """Partition only quadrature. Keep the transported basis, curvature, ds and ownership global."""
    dim = len(skeleton["axes"])
    angles = as_integer(azimuths, "azimuths", 4)
    index = _ownership(skeleton, overlap)
    nodes = len(radii) * (angles if dim == 3 else 2)
    count = max(1, _MAX_SECTION_NODES // nodes)
    size = len(frame["position"])
    targets = {"density": f"Msol kpc^-{dim}", "velocity": _SPEED}
    if transport:
        targets.update(surface_velocity=_SPEED, magnetic_field=_GAUSS)
    fields: dict[str, tuple[Any, str, bool, bool, bool]] = {}
    for name, value in sources.items():
        if value is None:
            continue
        key = keys.get(name, "density" if name == "density" else "values")
        source: Any = _image_grid(value, key) if isinstance(value, ImageData) else value
        is_grid = isinstance(source, Mapping)
        if is_grid and name == "density" and key in source and np.any(np.ma.asarray(source[key]) < 0):
            raise ValueError("Density must be nonnegative.")
        vector = name in targets and name != "density"
        shape = None if is_grid else np.shape(source)
        tail = (dim,) if vector else ()
        per_station = transport and name == "surface_velocity" and shape == (size, 3)
        flat = shape == (size * nodes, *tail)
        if not is_grid and not per_station and not flat and shape != tail:
            raise ValueError(f"Supply a constant, a spatial field or correctly sized {name} samples.")
        fields[name] = (source, key, vector, per_station, flat)

    attributes = (
        "position",
        "normal",
        "binormal",
        "tangent",
        "curvature",
        "curvature_vector",
        "curvature_roundoff",
        "ds",
    )
    for start in range(0, size, count):
        stop = min(start + count, size)
        section = {name: frame[name][start:stop] for name in attributes if name in frame}
        section.update(branch=frame["branch"], reverse=frame["reverse"])
        pos, radial, owner = _sections(skeleton, section, radii, angles, index)
        samples = {}
        for name, (source, key, vector, per_station, flat) in fields.items():
            if per_station:
                v = _sample(skeleton, pos[:, 0, 0], source, key, target=_SPEED, vector=True, rows=slice(start, stop))
                samples[name] = SimArray(np.broadcast_to(np.asarray(v)[:, None, None, :], pos.shape), v.units)
            else:
                samples[name] = _sample(
                    skeleton,
                    pos,
                    source,
                    key,
                    target=targets.get(name),
                    vector=vector,
                    density=name == "density",
                    rows=slice(start * nodes, stop * nodes) if flat else None,
                )
        yield _Section(section, pos, radial, owner, samples)


def _join_blocks(parts: list[Any]) -> Any:
    """Join only station-indexed results, retaining the original physical units."""
    first = parts[0]
    if len(parts) == 1:
        return first
    if isinstance(first, Mapping):
        return {key: _join_blocks([p[key] for p in parts]) for key in first}
    array = np.concatenate([np.asarray(p) for p in parts])
    return SimArray(array, first.units) if isinstance(first, SimArray) else array
