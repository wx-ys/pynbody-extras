"""Share ordered traversals between physical projections and optional linear rendering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import has_negative_weight
from pynbodyext.util.rays import _prepare, projection_fields

from ._distribution import distribution
from ._reduce import _relative_paths, reduce_projections
from .gradients import _Chords, _midpoints, _moments
from .render import _detector_image, _entry_depths, _grid_trace, _render_batches

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.array import SimArray

    from pynbodyext.imaging.image import ImageData
    from pynbodyext.util.camera import Camera

    from .render import RenderResult, _Segments
    from .stars import StellarLayer
    from .transfer import TransferFunction
    from .voronoi import VoronoiVolume

_Projection = tuple[str, str, str, str | None]
_XYZ = tuple[str, str, str]


def _vector_scales(fields: Mapping[str, Any], keys: _XYZ, mesh: VoronoiVolume | None) -> np.ndarray:
    """Convert only gathered samples to the unit of the first physical component."""
    if mesh is not None and any(key in mesh._gradients for key in keys):
        raise ValueError("Reconstructed vector components with gradients are unsupported.")
    target = fields[keys[0]].units
    try:
        scale = np.array([fields[key].units.ratio(target) for key in keys], dtype=float)
    except (units.UnitsException, ArithmeticError, KeyError, ValueError) as exc:
        raise ValueError(f"Vector components {keys} require compatible units.") from exc
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError(f"Invalid unit conversion for vector components {keys}.")
    return scale


def _basis(camera: Camera, first: int, stop: int, transverse: bool) -> dict[str, np.ndarray]:
    """Use a common orthographic frame or independent right-handed frames per radial ray."""
    if camera.projection == "orthographic":
        return {"los": camera.normal, "horizontal": camera.horizontal, "vertical": camera.vertical}
    start, end = camera.rays(first, stop)
    los = end - start
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    basis = {"los": los}
    if transverse:
        # Project camera north onto the local tangent plane. At its poles
        # use camera right to set the otherwise ambiguous roll.
        right = np.cross(camera.vertical, los)
        poles = np.linalg.norm(right, axis=1) < 1e-12
        right[poles] = camera.horizontal - (los[poles] @ camera.horizontal)[:, None] * los[poles]
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        basis.update(horizontal=right, vertical=np.cross(los, right))
    return basis


def _project_vectors(
    camera: Camera,
    first: int,
    stop: int,
    offsets: np.ndarray,
    samples: dict[str, np.ndarray],
    vectors: Mapping[str, _XYZ],
    scales: dict[_XYZ, np.ndarray],
) -> None:
    """Project each xyz sample before reducing it, without stacking a second copy of the batch."""
    basis = _basis(camera, first, stop, any(not key.endswith(".los") for key in vectors))
    counts = np.diff(offsets)
    for xyz, scale in scales.items():
        columns = [np.asarray(samples[key], dtype=float) for key in xyz]
        valid = np.isfinite(columns[0]) & np.isfinite(columns[1]) & np.isfinite(columns[2])
        if not valid.all():
            # Omit the whole sample before arithmetic, including unit conversion.
            columns = [np.where(valid, col, np.nan) for col in columns]
        with np.errstate(over="raise", invalid="raise"):
            x, y, z = (col if factor == 1 else col * factor for col, factor in zip(columns, scale, strict=True))
            for name, components in vectors.items():
                if components != xyz:
                    continue
                axis = basis[name.rsplit(".", 1)[1]]
                a, b, c = axis if axis.ndim == 1 else np.repeat(axis.T, counts, axis=1)
                values = x * a
                values += y * b
                values += z * c
                samples[name] = values


def _affine(
    mesh: VoronoiVolume,
    specs: list[_Projection],
    samples: dict[str, np.ndarray],
    chords: _Chords,
    batch: _Segments,
    outputs: dict[str, np.ndarray],
    rows: slice,
) -> None:
    """Evaluate exact limited moments on the original mesh, even for an opaque render."""
    (ids,), lengths, offsets, _ = batch
    mid, direction = chords.mid, chords.direction
    extrema = {}
    dispersions = {}
    for out, statistic, key, weight in specs:
        if statistic in ("minimum", "maximum", "peak_depth"):
            if key not in extrema:
                extrema[key] = chords.extrema(samples[key], mesh._gradients[key], offsets)
            outputs[out][rows] = extrema[key][statistic]
            continue
        model = mesh._gradients.get(key)
        weights = None if weight is None else samples[weight]
        weight_model = None if weight is None else mesh._gradients.get(weight)
        if statistic in ("std", "variance"):
            pair = key, weight
            if pair not in dispersions:
                dispersions[pair] = chords.dispersion(samples[key], model, weights, weight_model, offsets)
            sigma = dispersions[pair]
            outputs[out][rows] = sigma if statistic == "std" else sigma**2
            continue
        if statistic == "weight_integral":
            support = chords.weight_integral(samples[key], weights, weight_model, offsets)
            if not np.isfinite(support).all():
                raise OverflowError("Weight integral exceeds floating-point range. Please rescale the weights.")
            outputs[out][rows] = support
            continue
        numerator, path = _moments(
            mesh._index, ids, mid, direction, lengths, samples[key], model, weights, weight_model
        )
        support = np.add.reduceat(path, offsets[:-1])
        total = np.add.reduceat(numerator, offsets[:-1])
        if statistic == "integral":
            outputs[out][rows] = np.where(support > 0, total, np.nan)
        else:
            np.divide(total, support, out=outputs[out][rows], where=support > 0)


_Groups = dict[tuple[str, str | None], list[tuple[str, str]]]


def _partition(
    projections: tuple[_Projection, ...], mesh: VoronoiVolume | None, columns: Mapping[str, np.ndarray]
) -> tuple[list[_Projection], list[_Projection], _Groups]:
    """Dispatch by statistic and group path distributions by field and weight."""
    rescale = set()
    for name in {weight for _, _, _, weight in projections if weight is not None}:
        w = columns[name]
        if has_negative_weight(w):
            raise ValueError("Weight values must be nonnegative.")
        # Prefer the fused native mean for ordinary ranges. Extreme units
        # need the normalized path and centered moments used for RMS.
        if np.fmax.reduce(w, axis=None, initial=0) > 1e150 or np.any((w > 0) & (w < 1e-150)):
            rescale.add(name)
    ordinary, affine = [], []
    grouped: _Groups = {}
    moments = {(key, w) for _, mode, key, w in projections if mode in ("rms", "skewness")}
    for spec in projections:
        out, statistic, key, weight = spec
        shared = (key, weight) in moments or weight in rescale
        if (shared and statistic in ("mean", "std", "variance", "rms", "skewness")) or (
            statistic.startswith("p") and statistic != "peak_depth"
        ):
            grouped.setdefault((key, weight), []).append((out, statistic))
            continue
        # Coverage describes the finite cell path, independently of any reconstruction.
        if mesh is not None and statistic != "coverage" and (key in mesh._gradients or weight in mesh._gradients):
            affine.append(spec)
        else:
            ordinary.append(spec)
    return ordinary, affine, grouped


def _distributions(
    mesh: VoronoiVolume | None,
    grouped: _Groups,
    samples: dict[str, np.ndarray],
    chords: _Chords | None,
    batch: _Segments,
    outputs: dict[str, np.ndarray],
    rows: slice,
) -> None:
    """Gather one piecewise linear distribution per requested scalar and weight."""
    _, lengths, offsets, _ = batch
    for (key, weight), requests in grouped.items():
        values = samples[key]
        weights = None if weight is None else samples[weight]
        if mesh is not None and chords is not None and (key in mesh._gradients or weight in mesh._gradients):
            pieces, origin = chords.pieces(
                values,
                mesh._gradients.get(key),
                weights,
                None if weight is None else mesh._gradients.get(weight),
                offsets,
            )
        else:
            path = np.where(np.isfinite(values), lengths, 0.0)
            if weights is not None:
                w = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
                path, _ = _relative_paths(path, w, w, offsets)
            pieces = (values, values, path, path, offsets)
            origin = None
        maps = distribution(pieces, [mode for _, mode in requests], origin)
        for name, mode in requests:
            outputs[name][rows] = maps[mode]


def observe(
    source: Mapping[str, Any] | VoronoiVolume,
    camera: Camera,
    projections: tuple[_Projection, ...],
    transfer: TransferFunction | None,
    stars: StellarLayer | None,
    batch_size: int,
    *,
    vectors: Mapping[str, _XYZ] | None = None,
    trace_override: Callable[[int, int], _Segments] | None = None,
    clipped_grid: Mapping[str, Any] | None = None,
) -> tuple[dict[str, ImageData], RenderResult | None]:
    """Use one traversal per batch, with one gathered array per requested scalar."""
    nx, ny = camera.resolution
    vectors = {} if vectors is None else vectors
    names = projection_fields(projections, vectors)
    mesh = None if isinstance(source, Mapping) else source
    trace: Callable[[int, int], _Segments]
    reconstruct = None
    clipped = clipped_grid
    if not isinstance(source, Mapping):
        fields = source._fields

        def trace_mesh(first: int, stop: int) -> _Segments:
            return source._trace(*camera.rays(first, stop))

        trace = trace_mesh
        if transfer is not None:
            reconstruct = source._reconstructor(camera, transfer)
    else:
        if any(key in source for key in vectors):
            raise ValueError("A projected vector component would shadow a physical input column.")
        all_names = tuple(dict.fromkeys((*names, *(transfer.fields if transfer else ()))))
        # Adaptive leaves already supply validated one-dimensional columns.
        fields = dict(source) if trace_override is not None else _prepare(source, all_names[0], all_names[1:])
        trace = _grid_trace(fields, camera) if trace_override is None else trace_override
        if trace_override is None and not fields["periodic"]:
            clipped = fields

    columns = {key: np.asarray(fields[key]) for key in names}
    scales = {xyz: _vector_scales(fields, xyz, mesh) for xyz in dict.fromkeys(vectors.values())}
    ordinary, affine, grouped = _partition(projections, mesh, columns)
    outputs = {out: np.full(nx * ny, np.nan) for out, *_ in projections}
    needs_entry = any(statistic == "peak_depth" for _, statistic, *_ in ordinary)

    def collect(first: int, stop: int, batch: _Segments, shared: Mapping[str, SimArray]) -> None:
        idx, lengths, offsets, distance = batch
        samples = {k: np.asarray(shared[k]) if k in shared else field[idx] for k, field in columns.items()}
        if vectors:
            _project_vectors(camera, first, stop, offsets, samples, vectors, scales)
        if ordinary:
            entry = _entry_depths(clipped, camera, first, stop) if needs_entry and clipped is not None else None
            result = reduce_projections(
                samples, ordinary, lengths, offsets, distance, cartesian=mesh is None, entry_depths=entry
            )
            for spec, values in zip(ordinary, result, strict=True):
                outputs[spec[0]][first:stop] = values
        chords = None
        if mesh is not None and (affine or any(k in mesh._gradients or w in mesh._gradients for k, w in grouped)):
            mid, direction = _midpoints(*camera.rays(first, stop), lengths, offsets)
            chords = _Chords(mesh._index, idx[0], mid, direction, lengths)
            if affine:
                _affine(mesh, affine, samples, chords, batch, outputs, slice(first, stop))
        if grouped:
            _distributions(mesh, grouped, samples, chords, batch, outputs, slice(first, stop))

    frame = None
    if transfer is not None:
        frame = _render_batches(
            camera,
            transfer,
            batch_size,
            fields,
            trace,
            stars=stars,
            clipped_grid=clipped,
            reconstruct=reconstruct,
            collect=collect,
        )
    else:
        for first in range(0, nx * ny, batch_size):
            stop = min(first + batch_size, nx * ny)
            collect(first, stop, trace(first, stop), {})

    return _images(camera, projections, fields, outputs, vectors), frame


def _images(
    camera: Camera,
    projections: tuple[_Projection, ...],
    fields: Mapping[str, Any],
    outputs: dict[str, np.ndarray],
    vectors: Mapping[str, _XYZ],
) -> dict[str, ImageData]:
    """Keep detector validity and map units independent of the traversal used."""
    nx, ny = camera.resolution
    images = {}
    invalid = ~camera.valid_pixels.ravel() if camera.projection == "fisheye" else None
    for out, statistic, key, weight in projections:
        if invalid is not None:
            outputs[out][invalid] = 0.0 if statistic in ("coverage", "weight_integral") else np.nan
        unit = fields[vectors[key][0] if key in vectors else key].units
        if statistic == "integral":
            unit = unit * units.kpc
        elif statistic in ("coverage", "skewness"):
            unit = units.Unit("1")
        elif statistic == "variance":
            unit = unit**2
        elif statistic == "peak_depth":
            unit = units.kpc
        elif statistic == "weight_integral":
            unit = units.kpc if weight is None else fields[weight].units * units.kpc
        images[out] = _detector_image(camera, outputs[out].reshape(nx, ny).T, statistic, unit)
    return images
