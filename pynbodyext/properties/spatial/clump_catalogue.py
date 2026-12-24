"""Physical measurements and auditable selections on existing clump hierarchies."""

from collections.abc import Iterator, Mapping
from typing import Any, cast

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import CalcRuntime, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._measurements._radial import _physical, _real_scalar
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.properties._gas import gas_scalar
from pynbodyext.properties._neighbourhood import coordinates, minimum_image
from pynbodyext.properties.fields import _lengths
from pynbodyext.properties.gas.jeans import JeansAnalysis, jeans_scales
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import scalar_in_units as _scalar

from .clumps import ParticleClumps
from .surfaces import _axes, _geometry, clump_tree

__all__ = ["ClumpCatalogue", "GridClumpCatalogue", "grid_clump_catalogue"]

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
    count = np.asarray(groups["count"])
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
    tree = clump_tree(groups)
    n = len(groups["parent"])
    data: dict[str, Any] = {key: np.asarray(groups[key]).copy() for key in ("parent", "level", "count")}
    data["id"] = np.arange(1, n + 1)
    data["is_leaf"] = np.isin(data["id"], tree.leaves)
    columns = {key: np.full((n, 3) if key in _VECTOR else (n,), np.nan) for key in _UNITS}
    for i, rows in _members(groups, labels):
        weights = mass[rows]
        total = weights.sum()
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
        # Previously stored trees may only contain total_energy and is_bound.
        for key in ("is_bound", "total_energy", "potential_energy", "kinetic_energy", "thermal_energy"):
            if key in groups:
                data[key] = groups[key].copy()
    _selection(data, has_jeans=jeans is not None, **cuts)
    return data


@PropertyBase.dataclass
class ClumpCatalogue(PropertyBase[dict[str, Any]]):
    """Measure all nodes of a ParticleClumps source in the same particle view.

    Parameters
    ----------
    source : ParticleClumps
        Grouping calculated on the same particle selection and frame.
    jeans : calculator, optional
        Aligned JeansAnalysis supplying local resolution estimates.
    temperature_field : str, optional
        Particle temperature field in K, default temp.
    min_count : int, default 1
        Minimum membership count.
    min_mass : mass, default 0
        Minimum group mass in solar masses.
    leaves_only : bool, default False
        Retain only terminal groups in the selection.
    require_bound : bool, default False
        Require the upstream binding test to pass.
    max_unresolved_mass_fraction : float, optional
        Upper bound on the mass fraction failing the Jeans resolution check.

    Returns
    -------
    dict
        .run(sim).value contains group IDs, masses (Msol), centres (kpc),
        velocities (km/s), selected flags, selected_count and rejection reasons.

    See Also
    --------
    grid_clump_catalogue : Summarize a segmented density grid instead.

    Notes
    -----
    Keep original one-based IDs. Apply the selected mask and sum mass only
    over disjoint nodes, e.g. leaves. Each reasons tuple lists every failed
    cut for that row. All numerical cuts are inclusive. The first member
    attaining peak density wins ties. Compact periodic groups are unwrapped
    relative to their first member and centers wrapped into the primary box.

    Volume is sum(mass/density), radius is that of an equal-volume sphere.
    Centers, temperatures and Jeans scales are mass weighted unless named
    otherwise. Velocity dispersion is the three-dimensional RMS relative
    to the bulk flow. Missing optional measurements are NaN. Only a source
    with binding=True supplies binding energies and is_bound.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ClumpCatalogue, ParticleClumps
    >>> groups = ParticleClumps("1.1 kpc")
    >>> table = ClumpCatalogue(source=groups)(gas)
    >>> np.testing.assert_allclose(table["mass"], [2])
    >>> assert table["selected_count"] == 1
    """

    signature_name = "pynbodyext.properties.ClumpCatalogue"
    source: Param[Any]
    jeans: Param[Any] = Param(default=None, kw_only=True)
    temperature_field: str | None = Param.static(default="temp", kw_only=True)
    min_count: int = Param.static(default=1, kw_only=True)
    min_mass: Param[Any] = Param(default=0.0, target_units="Msol", kw_only=True)
    leaves_only: bool = Param.static(default=False, kw_only=True)
    require_bound: bool = Param.static(default=False, kw_only=True)
    max_unresolved_mass_fraction: float | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.source, ParticleClumps) or (
            self.jeans is not None and not isinstance(self.jeans, JeansAnalysis)
        ):
            raise ValueError("Supply ParticleClumps and optionally JeansAnalysis.")
        for node in (self.source, self.jeans):
            if node is not None and (node.scope.transforms or node.scope.filter is not None):
                raise ValueError("Apply filters and transforms to ClumpCatalogue or its Pipeline.")
        if self.temperature_field is not None and (
            not isinstance(self.temperature_field, str) or not self.temperature_field.strip()
        ):
            raise ValueError("Supply a nonempty temperature_field or None.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Recover the grouping box size in kpc when the source specifies it but its result omits it."""
        values = super().resolve_params(runtime)
        # Only older periodic trees lack the resolved box. Resolve their
        # original parameter without mutating a shared or stored result.
        source = cast("ParticleClumps", self.source)
        if source.box_size is not None and "box_size" not in values["source"]:
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "source", "box_size"))
            box = resolve_value_for(resolver, source.box_size, field_name="pos")
            if box is not None:
                scale = runtime.sim["pos"].units.ratio("kpc", **runtime.sim.conversion_context())
                values["source"] = {**values["source"], "box_size": SimArray(box * scale, "kpc")}
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure particle groups on the original selection and flag groups passing the catalogue cuts."""
        groups = params.source
        density_field = cast("ParticleClumps", self.source).density_field
        box = float(groups["box_size"].in_units("kpc")) if "box_size" in groups else None
        xyz, scale = coordinates(sim, None)
        xyz = xyz * scale
        if box is not None:
            xyz %= box
        mass = gas_scalar(sim, "mass", "Msol")
        fields = set(sim.keys()).union(sim.loadable_keys())
        density = gas_scalar(sim, density_field, "Msol kpc^-3") if density_field in fields else None
        volume = (
            None if density is None else np.divide(mass, density, out=np.full(len(mass), np.nan), where=density > 0)
        )
        vel = _physical(sim, "vel", "km s^-1") if "vel" in fields and units.has_unit(sim["vel"]) else None
        temp = gas_scalar(sim, params.temperature_field, "K") if params.temperature_field in fields else None
        return _catalogue(
            groups,
            groups["labels"],
            xyz,
            mass,
            density=density,
            volume=volume,
            velocity=vel,
            temperature=temp,
            jeans=params.jeans,
            box=box,
            min_count=params.min_count,
            min_mass=params.min_mass,
            leaves_only=params.leaves_only,
            require_bound=params.require_bound,
            max_unresolved_mass_fraction=params.max_unresolved_mass_fraction,
        )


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
        if field.get("periodic", False) or _axes(field) != _axes(grid) or len(field["edges"]) != 3:
            raise ValueError("All grids must share the same geometry.")
        for e, f in zip(edges, field["edges"], strict=True):
            if np.shape(f) != e.shape or not np.allclose(e, _lengths(f), rtol=1e-12, atol=0):
                raise ValueError("All grids must share the same cell boundaries.")
        field = field["values"]
    if (
        np.shape(field) != mask.shape + ((3,) if vector else ())
        or not units.has_unit(field)
        or np.asarray(field).dtype.kind not in "iuf"
    ):
        raise ValueError(f"Supply an aligned, unit-bearing grid in {target}.")
    context = field.conversion_context() if hasattr(field, "conversion_context") else {}
    values = np.asarray(field, dtype=float)[mask] * field.units.ratio(target, **context)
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
    edges, raw, unit = _geometry(grid, "density")
    labels = np.asarray(groups["labels"])
    if labels.shape[1:] != raw.shape or not len(labels) or "is_bound" in groups:
        raise ValueError("Supply GridClumps labels matching the density grid.")
    mask = np.any(labels, axis=0)
    context = grid["density"].conversion_context() if hasattr(grid["density"], "conversion_context") else {}
    rho = raw[mask] * unit.ratio("Msol kpc^-3", **context)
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
    if not np.allclose(data["volume"], groups["volume"], rtol=1e-10, atol=0):
        raise ValueError("The density grid disagrees with the clump cell volumes.")
    return data


@PostprocessorBase.dataclass
class GridClumpCatalogue(PostprocessorBase[dict[str, Any]]):
    """Measure and select connected grid regions in a calculation pipeline.

    Parameters
    ----------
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
    source : Pipeline
        Aligned groups and grid, optionally velocity, temperature and sound_speed.

    Returns
    -------
    dict
        .run(sim).value contains group masses in Msol, centres in kpc, selected
        flags, selected_count and rejection reasons.

    See Also
    --------
    grid_clump_catalogue : Work with existing group and grid mappings.

    Notes
    -----
    Each cell contributes its volume times density to the group mass. Selection
    leaves rejected rows available for inspection. Jeans resolution requires sound
    speed. Groups at different levels can share mass.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GridClumpCatalogue, ParticleDeposit, GridClumps
    >>> from pynbodyext.calculate import Bin1D
    >>> bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]) @ Bin1D("z", edges=[0, 1])
    >>> src = ParticleDeposit(bins, method="ngp")
    >>> from pynbodyext.calculate import Pipeline
    >>> groups = GridClumps([0.5], source=src)
    >>> inputs = Pipeline({"groups": groups, "grid": src})
    >>> out = GridClumpCatalogue(source=inputs, min_mass=3)(gas)
    >>> np.testing.assert_allclose(out["mass"], [2])
    >>> assert out["selected_count"] == 0
    """

    signature_name = "pynbodyext.properties.GridClumpCatalogue"
    min_count: int = 1
    min_mass: Any = 0.0
    leaves_only: bool = False
    max_unresolved_mass_fraction: float | None = None
    min_length_ratio: float = 1.0
    min_mass_ratio: float = 1.0

    def process(self, value: Any) -> dict[str, Any]:
        """Measure connected grid regions and flag those passing the size, mass and optional Jeans cuts."""
        return grid_clump_catalogue(
            **value,
            min_count=self.min_count,
            min_mass=self.min_mass,
            leaves_only=self.leaves_only,
            max_unresolved_mass_fraction=self.max_unresolved_mass_fraction,
            min_length_ratio=self.min_length_ratio,
            min_mass_ratio=self.min_mass_ratio,
        )
