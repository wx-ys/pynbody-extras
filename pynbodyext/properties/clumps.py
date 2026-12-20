"""Connected image segments and density hierarchies of particle groups."""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy import ndimage
from scipy.spatial import cKDTree

from pynbodyext.calculate import CalcRuntime, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.filters.filt import ValueLike

from ._gas import _boundaries, freeze_axis, gas_scalar
from ._neighbourhood import check_integer, coordinates
from .binding import SelfBinding, _real_scalar
from .columns import _scalar
from .observables import gas_projection_image

__all__ = ["ImageClumps", "ParticleClumps", "segment_image"]

_DENSITY = "Msol kpc^-3"


def segment_image(
    data: Any, threshold: Any, *, connectivity: int = 8, min_pixels: int = 1, surface_brightness: bool = False
) -> dict[str, np.ndarray]:
    """Find 4- or 8-connected regions of finite pixels at or above threshold.

    Pass ImageData, a typed binned map, or a plain array in image order.
    Thresholds use the original pixel values. With surface_brightness=True
    the morphology statistics weight pixels by physical area. Labels are
    always in image order (row y, column x). Zero denotes background.
    Row i of count, gini and m20 describes label i+1. Undefined morphology
    is NaN, including M20 on signed flux or fewer than two positive pixels.
    """
    from pynbodyext.plot.image import ImageData, as_image

    check_integer(min_pixels, "min_pixels")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if not isinstance(surface_brightness, bool):
        raise ValueError("surface_brightness must be a boolean.")
    image = as_image(data)
    if image.data.dtype.kind not in "iuf":
        raise ValueError("Image pixels must be real numbers.")
    target = image.units if image.units is not None else getattr(data, "units", "1")
    if target is None or isinstance(target, units.NoUnit):
        target = "1"
    cut = _scalar(threshold, target, "threshold")
    mask = np.isfinite(image.data) & (image.data >= cut)
    raw, nlabels = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, connectivity // 4))
    counts = np.bincount(raw.ravel(), minlength=nlabels + 1)
    keep = counts >= min_pixels
    keep[0] = False
    labels = np.where(keep, np.cumsum(keep), 0)[raw]
    count = counts[keep]
    gini, m20 = np.full(len(count), np.nan), np.full(len(count), np.nan)
    # Restrict each measurement to its bounding box while preserving the
    # original axis spacing and units on nonuniform grids.
    if len(count):
        for i, (rows, cols) in enumerate(ndimage.find_objects(labels)):
            if count[i] < 2:
                continue
            segment = labels[rows, cols] == i + 1
            pixels = image.data[rows, cols]
            flux = pixels[segment]
            if not np.any(flux):
                continue
            region = ImageData(
                pixels,
                x_edges=None if image.x_edges is None else image.x_edges[cols.start : cols.stop + 1],
                y_edges=None if image.y_edges is None else image.y_edges[rows.start : rows.stop + 1],
                x_units=image.x_units,
                y_units=image.y_units,
            )
            morphology = region.process.morphology
            gini[i] = morphology.gini(mask=segment, surface_brightness=surface_brightness)
            if np.all(flux >= 0) and np.count_nonzero(flux) >= 2:
                m20[i] = morphology.m20(mask=segment, surface_brightness=surface_brightness)
    return {"labels": labels, "count": count, "gini": gini, "m20": m20}


@PostprocessorBase.dataclass
class ImageClumps(PostprocessorBase[dict[str, np.ndarray]]):
    """Segment a map or a named field from a projected measurement or bin grid.

    For example, use field="column_density" with a ColumnDensity source,
    or field="mass.sum" with a two-dimensional bin calculator.
    """

    signature_name = "pynbodyext.properties.ImageClumps"

    threshold: Any
    field: str | None = None
    connectivity: int = 8
    min_pixels: int = 1
    surface_brightness: bool = False

    def process(self, value: Any) -> dict[str, np.ndarray]:
        if self.field is not None:
            if isinstance(value, Mapping) and "x_edges" in value and "y_edges" in value:
                value = gas_projection_image(value, self.field)
            else:
                value = value[self.field]
        return segment_image(
            value,
            self.threshold,
            connectivity=self.connectivity,
            min_pixels=self.min_pixels,
            surface_brightness=self.surface_brightness,
        )


def _components(xyz: np.ndarray, box_size: float | None, link: float) -> Iterator[np.ndarray]:
    """Traverse one component at a time without materializing the full pair graph."""
    tree = cKDTree(xyz, boxsize=box_size)
    unseen = np.ones(len(xyz), dtype=bool)
    queue = np.empty(len(xyz), dtype=np.intp)
    remaining = len(xyz)
    for start in range(len(xyz)):
        if not unseen[start]:
            continue
        queue[0] = start
        unseen[start] = False
        remaining -= 1
        head, end = 0, 1
        while head < end and remaining:
            near = np.asarray(tree.query_ball_point(xyz[queue[head]], link), dtype=np.intp)
            new = near[unseen[near]]
            unseen[new] = False
            queue[end : end + len(new)] = new
            end += len(new)
            remaining -= len(new)
            head += 1
        yield queue[:end]


@PropertyBase.dataclass
class ParticleClumps(PropertyBase[dict[str, Any]]):
    """Find friends-of-friends groups and nested density contours.

    Edges join particles at most linking_length apart in 3-D. Numeric lengths
    use position units. A positive box_size enables a periodic cubic box
    and is also returned as a physical length in kpc.
    Omit density_thresholds for one level containing all selected particles.
    Otherwise each level uses particles at or above its increasing density
    threshold (numbers in Msol/kpc³). The density field must be supplied.
    Apply family, temperature and other selection criteria before grouping.

    labels[level, particle] uses zero for unassigned particles and global
    one-based group IDs in level then input order. For ID i+1, level[i],
    count[i], mass[i], parent[i] (zero for roots) and is_leaf[i] describe
    that group. Even single-child branches retain their levels. Groups on
    different levels can contain the same mass.

    binding=True also evaluates SelfBinding on each retained group, returning
    potential_energy, kinetic_energy, thermal_energy, total_energy and
    is_bound without pruning members. Unwrap any periodic
    boundaries before computing isolated binding energies. A stored gas
    specific energy field can supply the optional thermal contribution.
    """

    signature_name = "pynbodyext.properties.ParticleClumps"

    linking_length: Param[ValueLike] = Param(field_name="pos")
    density_thresholds: Param[Any] = Param(default=(), target_units=_DENSITY, kw_only=True)
    density_field: str = Param.static(default="rho", kw_only=True)
    min_particles: int = Param.static(default=2, kw_only=True)
    box_size: Param[Any] = Param(default=None, field_name="pos", kw_only=True)
    binding: bool = Param.static(default=False, kw_only=True)
    softening: Param[ValueLike] = Param(default=0.0, field_name="pos", kw_only=True)
    thermal_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "density_thresholds")
        check_integer(self.min_particles, "min_particles")
        if not isinstance(self.density_field, str) or not self.density_field.strip():
            raise ValueError("density_field must be a nonempty field name.")
        if not isinstance(self.binding, bool):
            raise ValueError("binding must be a boolean.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        values = super().resolve_params(runtime)
        cuts = values["density_thresholds"]
        if isinstance(cuts, (list, tuple)):
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "density_thresholds"))
            values["density_thresholds"] = [resolve_value_for(resolver, cut, target_units=_DENSITY) for cut in cuts]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        link = params.linking_length
        if not _real_scalar(link) or not 0 < link < np.inf:
            raise ValueError("linking_length must be a finite positive length.")
        if not _real_scalar(params.softening) or not 0 <= params.softening < np.inf:
            raise ValueError("softening must be a finite nonnegative length.")
        if not params.binding and (params.softening or params.thermal_field is not None):
            raise ValueError("softening and thermal_field require binding=True.")
        if params.binding and params.box_size is not None:
            raise ValueError("For isolated binding, unwrap positions and omit box_size.")
        budget = SelfBinding(softening=params.softening, thermal_field=params.thermal_field) if params.binding else None
        cuts = _boundaries(params.density_thresholds, "density_thresholds")
        if cuts.size and cuts[0] < 0:
            raise ValueError("density_thresholds must be nonnegative.")
        xyz, scale = coordinates(sim, params.box_size)
        mass = gas_scalar(sim, "mass", "Msol")
        density = gas_scalar(sim, params.density_field, _DENSITY) if cuts.size else None
        labels = np.zeros((max(1, len(cuts)), len(sim)), dtype=np.intp)
        parents: list[int] = []
        counts: list[int] = []
        levels: list[int] = []
        masses: list[float] = []
        energies: dict[str, list[float]] = {key: [] for key in ("potential", "kinetic", "thermal", "total")}
        bound: list[bool] = []
        for level, row in enumerate(labels):
            selected = np.arange(len(sim)) if density is None else np.flatnonzero(density >= cuts[level])
            if len(selected) < params.min_particles:
                break
            for group in _components(xyz[selected], params.box_size, link):
                if len(group) < params.min_particles:
                    continue
                members = selected[group]
                parents.append(int(labels[level - 1, members[0]]) if level else 0)
                row[members] = len(parents)
                counts.append(len(members))
                levels.append(level)
                masses.append(float(mass[members].sum()))
                if budget is not None:
                    result = budget(sim[np.sort(members)])
                    for key, column in energies.items():
                        column.append(float(result[key]))
                    bound.append(bool(result["is_bound"]))
        parent = np.asarray(parents, dtype=np.intp)
        output: dict[str, Any] = {
            "labels": labels,
            "density_thresholds": SimArray(cuts.copy(), _DENSITY),
            "parent": parent,
            "level": np.asarray(levels, dtype=np.intp),
            "is_leaf": np.bincount(parent, minlength=len(parents) + 1)[1:] == 0,
            "count": np.asarray(counts, dtype=np.intp),
            "mass": SimArray(masses, "Msol"),
        }
        if params.box_size is not None:
            output["box_size"] = SimArray(params.box_size * scale, "kpc")
        if budget is not None:
            for key, column in energies.items():
                output[f"{key}_energy"] = SimArray(column, "Msol km^2 s^-2")
            output["is_bound"] = np.asarray(bound, dtype=bool)
        return output
