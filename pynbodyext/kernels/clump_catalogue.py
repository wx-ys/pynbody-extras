"""Physical measurements and auditable selections on existing clump hierarchies."""

from collections.abc import Iterator, Mapping
from math import fsum
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.jeans import jeans_scales
from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.kernels.surfaces import _check_grid_alignment, _clump_index, _geometry, check_group_grid
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import _real_scalar
from pynbodyext.util.arrays import (
    array_unit_source,
    quantity_scale,
    quantity_values,
    required_array,
    scalar_in_units as _scalar,
)
from pynbodyext.util.rays import _axes

__all__ = ["grid_clump_catalogue"]

_UNITS = {
    "mass": "Msol",
    "volume": "kpc^3",
    "mean_density": "Msol kpc^-3",
    "effective_radius": "kpc",
    "peak_density": "Msol kpc^-3",
    "peak_position": "kpc",
    "center": "kpc",
    "parent_distance": "kpc",
    "velocity": "km s^-1",
    "velocity_dispersion": "km s^-1",
    "kinetic_energy": "Msol km^2 s^-2",
    "angular_momentum": "Msol kpc km s^-1",
    "temperature": "K",
    "jeans_length": "kpc",
    "jeans_mass": "Msol",
    "volume_weighted_jeans_mass": "Msol",
    "unresolved_mass_fraction": "1",
}
_VECTOR = {"peak_position", "center", "velocity", "angular_momentum"}


def _members(groups: Mapping[str, Any], labels: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Group only occupied elements once per level, preserving peak tie order."""
    level = np.asarray(groups["level"])
    count = np.asarray(required_array(groups["count"], "count"))
    if count.shape != level.shape or count.dtype.kind not in "iu":
        raise ValueError("Expected a count per clump.")
    found = 0
    for depth, row in enumerate(labels):
        used = np.flatnonzero(row)
        if not len(used):
            continue
        ordered = used[np.argsort(row[used], kind="stable")]
        for members in np.split(ordered, np.flatnonzero(np.diff(row[ordered])) + 1):
            index = int(row[members[0]]) - 1
            if level[index] != depth or count[index] != len(members):
                raise ValueError("Labels disagree with clump levels or counts.")
            if depth and np.any(labels[depth - 1, members] != groups["parent"][index]):
                raise ValueError("A child must be contained in its parent.")
            found += 1
            yield index, members
    if found != len(level):
        raise ValueError("Missing clump labels.")


def _selection(
    data: dict[str, Any],
    *,
    min_count: int,
    min_mass: Any,
    leaves_only: bool,
    require_bound: bool,
    max_unresolved_mass_fraction: float | None,
    has_jeans: bool,
) -> None:
    check_integer(min_count, "min_count")
    threshold = _scalar(min_mass, "Msol", "min_mass")
    if threshold < 0 or not isinstance(leaves_only, bool) or not isinstance(require_bound, bool):
        raise ValueError("Supply a nonnegative min_mass and boolean leaves_only and require_bound.")
    failed = {"min_count": data["count"] < min_count, "min_mass": np.asarray(data["mass"]) < threshold}
    if leaves_only:
        failed["not_leaf"] = ~data["is_leaf"]
    if require_bound:
        if "is_bound" not in data:
            raise ValueError("require_bound needs ParticleClumps(binding=True).")
        failed["not_bound"] = ~data["is_bound"]
    limit = max_unresolved_mass_fraction
    if limit is not None:
        if not has_jeans or not _real_scalar(limit) or not 0 <= limit <= 1:
            raise ValueError("Supply Jeans diagnostics and a maximum unresolved mass fraction in [0, 1].")
        failed["max_unresolved_mass_fraction"] = ~(np.asarray(data["unresolved_mass_fraction"]) <= limit)
    data["selected"] = ~np.logical_or.reduce(list(failed.values()))
    data["selected_count"] = int(data["selected"].sum())
    data["reasons"] = tuple(tuple(key for key, mask in failed.items() if mask[i]) for i in range(len(data["id"])))


def _kinematics(
    columns: dict[str, np.ndarray], i: int, velocity: np.ndarray, offset: np.ndarray, weights: np.ndarray
) -> None:
    """Internal motions relative to the mass-weighted bulk velocity."""
    total = columns["mass"][i]
    bulk = velocity[weights.argmax()]
    vel = velocity - bulk
    mean = weights @ vel / total
    dv = vel - mean
    twice_kinetic = np.dot(weights, np.einsum("ij,ij->i", dv, dv))
    columns["velocity"][i] = bulk + mean
    columns["velocity_dispersion"][i] = np.sqrt(twice_kinetic / total)
    columns["kinetic_energy"][i] = 0.5 * twice_kinetic
    columns["angular_momentum"][i] = weights @ np.cross(offset, dv)


def _catalogue(
    groups: Mapping[str, Any],
    labels: np.ndarray,
    pos: np.ndarray,
    mass: np.ndarray,
    *,
    density: np.ndarray | None,
    volume: np.ndarray | None,
    velocity: np.ndarray | None,
    temperature: np.ndarray | None,
    jeans: Mapping[str, Any] | None,
    box: float | None = None,
    **cuts: Any,
) -> dict[str, Any]:
    tree = _clump_index(groups, snapshot=False)
    n = len(groups["parent"])
    data: dict[str, Any] = {key: np.asarray(groups[key]).copy() for key in ("parent", "level", "count")}
    data["id"] = np.arange(1, n + 1)
    data["is_leaf"] = np.isin(data["id"], tree.leaves)
    columns = {key: np.full((n, 3) if key in _VECTOR else (n,), np.nan) for key in _UNITS}
    for i, rows in _members(groups, labels):
        weights = mass[rows]
        total = fsum(weights)
        columns["mass"][i] = total
        if density is not None:
            peak = rows[np.argmax(density[rows])]
            columns["peak_density"][i] = density[peak]
            columns["peak_position"][i] = pos[peak]
        if volume is not None:
            size = volume[rows].sum()
            columns["volume"][i] = size
            if size > 0:
                columns["effective_radius"][i] = np.cbrt(3 * size / (4 * np.pi))
                columns["mean_density"][i] = total / size
                if jeans is not None:
                    columns["volume_weighted_jeans_mass"][i] = (
                        np.dot(volume[rows], np.asarray(jeans["jeans_mass"])[rows]) / size
                    )
        if total == 0:
            continue
        # Use local offsets for stability in snapshots with large translations or bulk motion.
        origin = pos[rows[0]]
        delta = minimum_image(pos[rows] - origin, box)
        center = weights @ delta / total
        columns["center"][i] = origin + center if box is None else (origin + center) % box
        if velocity is not None:
            _kinematics(columns, i, velocity[rows], delta - center, weights)
        if temperature is not None:
            columns["temperature"][i] = weights @ temperature[rows] / total
        if jeans is not None:
            for key in ("jeans_mass", "jeans_length"):
                columns[key][i] = weights @ np.asarray(jeans[key])[rows] / total
            columns["unresolved_mass_fraction"][i] = weights[~jeans["resolved"][rows]].sum() / total

    centers = columns["center"]
    child = data["parent"] > 0
    offset = centers[child] - centers[data["parent"][child] - 1]
    columns["parent_distance"][child] = np.linalg.norm(minimum_image(offset, box), axis=1)
    data.update({key: SimArray(array, _UNITS[key]) for key, array in columns.items()})
    if "is_bound" in groups:
        for key in ("is_bound", "total_energy", "potential_energy", "kinetic_energy", "thermal_energy"):
            if key not in groups:
                raise ValueError(f"Bound ParticleClumps result is missing {key}.")
            data[key] = groups[key].copy()
    _selection(data, has_jeans=jeans is not None, **cuts)
    return data


def _sample(
    field: Any,
    grid: Mapping[str, Any],
    edges: tuple[np.ndarray, ...],
    mask: np.ndarray,
    target: str,
    vector: bool = False,
) -> np.ndarray | None:
    if field is None:
        return None
    if isinstance(field, Mapping):
        _check_grid_alignment(grid, edges, field)
        field = field["values"]
    source = array_unit_source(field)
    if (
        np.shape(field) != mask.shape + ((3,) if vector else ())
        or not units.has_unit(source)
        or np.asarray(field).dtype.kind not in "iuf"
    ):
        raise ValueError(f"Supply an aligned, unit-bearing grid in {target}.")
    values = np.asarray(source, dtype=float)[mask] * quantity_scale(source, target)
    if np.ma.is_masked(field[mask]) or not np.isfinite(values).all() or (not vector and np.any(values < 0)):
        raise ValueError("Grid members require finite values with nonnegative temperature and sound speed.")
    return values


def grid_clump_catalogue(
    groups: Mapping[str, Any],
    grid: Mapping[str, Any],
    *,
    velocity: Any = None,
    temperature: Any = None,
    sound_speed: Any = None,
    min_count: int = 1,
    min_mass: Any = 0.0,
    leaves_only: bool = False,
    max_unresolved_mass_fraction: float | None = None,
    min_length_ratio: float = 1.0,
    min_mass_ratio: float = 1.0,
) -> dict[str, Any]:
    """Measure existing GridClumps labels on a matching physical density grid.

    Parameters
    ----------
    groups : mapping
        GridClumps labels and hierarchy.
    grid : mapping
        Physical density in Msol/kpc³ on the same grid as the labels.
    velocity : array-like or mapping, optional
        Cell velocities with xyz components last, in km/s.
    temperature : array-like or mapping, optional
        Cell temperatures in K.
    sound_speed : array-like or mapping, optional
        Cell sound speeds in km/s for Jeans diagnostics.
    min_count : int, default 1
        Minimum membership count.
    min_mass : mass, default 0
        Minimum group mass in solar masses.
    leaves_only : bool, default False
        Retain only terminal groups in the selection.
    max_unresolved_mass_fraction : float, optional
        Upper bound on the mass fraction failing the Jeans resolution check.
    min_length_ratio : float, default 1
        Minimum Jeans length divided by the largest cell width.
    min_mass_ratio : float, default 1
        Minimum Jeans mass divided by the cell mass.

    Returns
    -------
    dict
        Group masses in Msol, centres in kpc, selected flags, selected_count and
        rejection reasons.

    See Also
    --------
    grid_clumps : Identify the superlevel regions first.

    Notes
    -----
    Optional fields are aligned SimArrays or matching weighted grid results.
    Vectors always use xyz components. Cell mass is density times volume.
    With sound_speed, compare Jeans length to the largest cell width and
    Jeans mass to cell mass. Selection and shared columns follow ClumpCatalogue.
    No particle binding model is applied.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The density is 1 Msol/kpc³ throughout.

    >>> import numpy as np
    >>> from pynbodyext.properties import grid_clump_catalogue, grid_clumps
    >>> groups = grid_clumps(grid, [0.5])
    >>> out = grid_clump_catalogue(groups, grid)
    >>> np.testing.assert_allclose(out["mass"].in_units("Msol"), [8])
    >>> assert out["selected_count"] == 1
    """
    for cut in (min_length_ratio, min_mass_ratio):
        if not _real_scalar(cut) or not 0 <= cut < np.inf:
            raise ValueError("Resolution thresholds must be finite and nonnegative.")
    edges, raw, unit, _ = _geometry(grid, "density")
    check_group_grid(groups, grid)
    labels = np.asarray(required_array(groups["labels"], "labels"))
    if labels.shape[1:] != raw.shape or not len(labels) or "is_bound" in groups:
        raise ValueError("Supply GridClumps labels matching the density grid.")
    mask = np.any(labels, axis=0)
    rho = raw[mask] * unit.ratio("Msol kpc^-3")
    if not np.isfinite(rho).all() or np.any(rho < 0):
        raise ValueError("Clump cell densities must be finite and nonnegative.")
    indices = np.nonzero(mask)
    widths = np.column_stack([np.diff(e)[i] for e, i in zip(edges, indices, strict=True)])
    volume = widths.prod(axis=1)
    mass = rho * volume
    centers = {axis: (e[i] + e[i + 1]) / 2 for axis, e, i in zip(_axes(grid), edges, indices, strict=True)}
    pos = np.column_stack([centers[x] for x in "xyz"])
    sound = _sample(sound_speed, grid, edges, mask, "km s^-1")
    jeans: dict[str, Any] | None = None
    if sound is not None:
        jeans = jeans_scales(rho, sound)
        jeans["resolved"] = (np.asarray(jeans["jeans_length"]) / widths.max(axis=1) >= min_length_ratio) & (
            np.asarray(jeans["jeans_mass"]) / mass >= min_mass_ratio
        )
    data = _catalogue(
        groups,
        labels[:, mask],
        pos,
        mass,
        density=rho,
        volume=volume,
        velocity=_sample(velocity, grid, edges, mask, "km s^-1", True),
        temperature=_sample(temperature, grid, edges, mask, "K"),
        jeans=jeans,
        min_count=min_count,
        min_mass=min_mass,
        leaves_only=leaves_only,
        require_bound=False,
        max_unresolved_mass_fraction=max_unresolved_mass_fraction,
    )
    volume_column = required_array(groups["volume"], "volume")
    if (
        not units.has_unit(volume_column)
        or np.shape(volume_column) != data["volume"].shape
        or np.asarray(volume_column).dtype.kind not in "iuf"
    ):
        raise ValueError("Expected one physical volume per grid clump.")
    measured = quantity_values(volume_column, "kpc^3")
    if not np.isfinite(measured).all() or not np.allclose(np.asarray(data["volume"]), measured, rtol=1e-10, atol=0):
        raise ValueError("The density grid disagrees with the clump cell volumes.")
    return data
