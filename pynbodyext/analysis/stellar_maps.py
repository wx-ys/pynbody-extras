"""Project measured stellar memberships and orbital coordinates without refitting."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
from pynbody import family, units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.frequencies import FrequencyMap
from pynbodyext.analysis.stellar import StellarComponents, StellarFeatures
from pynbodyext.analysis.stellar_features import (
    check_shared_births,
    formation_boundary,
    formation_coordinates,
    stellar_targets,
)
from pynbodyext.calculate.bins.observations import Observation
from pynbodyext.imaging.image import ImageData, gaussian_smooth
from pynbodyext.imaging.volume import MultibandImage
from pynbodyext.kernels.intervals import assign_intervals
from pynbodyext.kernels.moments import gaussian_effective_count, gaussian_moments, grouped_velocity_moments
from pynbodyext.kernels.orbit_units import FREQUENCY, SPEED, physical
from pynbodyext.kernels.stellar_classification import validate_labels, validate_names
from pynbodyext.kernels.weighted_quantiles import weighted_percentiles
from pynbodyext.util._integers import as_integer
from pynbodyext.util._particle_fields import ParticleFamilyView, check_field_names, stored_field
from pynbodyext.util.arrays import increasing_edges, integer_ids, match_ids, scalar_in_units
from pynbodyext.util.camera import Camera, alignment_basis, point_pixels

_INTENSIVE = {"velocity": "mean", "dispersion": "disp", "age": "mean", "metallicity": "mean"}
_FIELDS = ("mass", "surface_density", "luminosity", *_INTENSIVE, "effective_count")
_RESERVED = {"total", "unmeasured"}


def _names(values: str | Sequence[str], label: str) -> tuple[str, ...]:
    names = (values,) if isinstance(values, str) else tuple(values)
    if not names or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError(f"Supply distinct nonempty {label}.")
    return names


def _sample(source: StellarFeatures | StellarComponents) -> StellarFeatures:
    sample = source.features if isinstance(source, StellarComponents) else source
    if not isinstance(sample, StellarFeatures):
        raise TypeError("Supply measured stellar features or a decomposition.")
    keys = integer_ids(sample.ids, "stellar IDs", unique=True)
    mass = physical(sample.mass, "Msol", "mass")
    if mass.shape != (len(keys),) or np.any(mass < 0):
        raise ValueError("Stellar IDs and nonnegative masses must align.")
    if isinstance(source, StellarComponents):
        validate_names(source.names)
        if _RESERVED.intersection(source.names):
            raise ValueError("Rename custom components named total or unmeasured before mapping.")
        validate_labels(source.labels, source.probabilities, len(sample.ids), len(source.names))
    return sample


def _expand(sample: StellarFeatures, sim: SimSnap | None) -> tuple[Mapping[str, Any], np.ndarray | None]:
    """Use an explicit wider stellar view only in the original physical chart."""
    if sim is None:
        return sample, None
    parent = stellar_targets(
        sim,
        center=np.asarray(sample.center),
        bulk=np.asarray(sample.bulk_velocity),
        period=sample.box_size,
        selection=None,
        aperture=None,
        id_field=sample.id_field,
        formation_field=sample.formation_field,
        formation_kind=sample.formation_kind,
    )
    i, j = match_ids(sample.ids, parent["ids"])
    if len(i) != len(sample.ids):
        raise ValueError("The supplied view must cover all measured stellar IDs.")
    check_shared_births(sample, parent, i, j)
    for field in ("mass", "position", "velocity"):
        if not np.allclose(np.asarray(sample[field])[i], np.asarray(parent[field])[j], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Stellar {field} differs at the supplied IDs. Use the same epoch and frame.")
    index = np.full(len(parent["ids"]), -1, dtype=np.intp)
    index[j] = i
    return parent, index


def _channels(
    source: Any, sample: Mapping[str, Any], index: np.ndarray | None, components: Any, soft: bool
) -> Iterator[tuple[str, np.ndarray]]:
    if not isinstance(soft, bool):
        raise ValueError("soft must be Boolean.")
    classified = isinstance(source, StellarComponents)
    names: tuple[str, ...] = ("total",)
    if classified:
        names += (*source.names, "unclassified")
    if index is not None:
        names += ("unmeasured",)
    selected = names if components is None else _names(components, "components")
    if set(selected).difference(names):
        raise ValueError(f"Unknown component. Choose from {names}.")
    n = len(sample["ids"])
    for name in selected:
        if name == "total":
            yield name, np.ones(n)
        elif name == "unmeasured":
            assert index is not None
            yield name, index == -1
        else:
            code = -1 if name == "unclassified" else source.names.index(name)
            if soft:
                weights = source.probabilities.sum(axis=1) == 0 if code == -1 else source.probabilities[:, code]
            else:
                weights = source.labels == code
            if index is not None:
                aligned = np.zeros(n)
                mask = index >= 0
                aligned[mask] = weights[index[mask]]
                weights = aligned
            yield name, weights


def _membership(source: StellarFeatures | StellarComponents, stars: Mapping[str, Any]) -> dict[str, Any]:
    """Record definitions for comparing measured views without duplicating particle tables."""
    data: dict[str, Any] = {"id_field": stars["id_field"], "measured": len(source.ids), "rows": len(stars["ids"])}
    if isinstance(source, StellarComponents):
        data.update(
            method=source.method,
            settings=dict(source.settings),
            seed=source.seed,
            weighting=source.weighting,
            min_probability=source.min_probability,
        )
    return data


def _camera(axis: np.ndarray, stars: Mapping[str, Any], view: Any, width: Any, depth: Any, resolution: Any) -> Camera:
    if isinstance(view, Camera):
        if view.projection != "orthographic" or any(x is not None for x in (width, depth, resolution)):
            raise ValueError("Use one orthographic Camera without width, depth or resolution overrides.")
        return view
    north = None
    if isinstance(view, str):
        if view not in ("face-on", "edge-on"):
            raise ValueError("Choose face-on, edge-on, an xyz normal or an orthographic Camera.")
        if not np.isfinite(axis).all():
            raise ValueError("Unresolved stellar axis. Supply a viewing direction or Camera.")
        z, _, y = alignment_basis(axis)
        view, north = (z, y) if view == "face-on" else (-y, z)
    if depth is None:
        radius = np.linalg.norm(np.asarray(stars["position"]), axis=1).max(initial=0.0)
        depth = max(1.0, 2.01 * radius)
    return Camera(
        (0, 0, 0), view, 30 if width is None else width, depth, 256 if resolution is None else resolution, north=north
    )


def _live_columns(sim: SimSnap | None, stars: Mapping[str, Any], columns: Mapping[str, Any] | None) -> dict[str, Any]:
    result = dict(columns or {})
    names = {k: v for k, v in result.items() if isinstance(v, str)}
    if names:
        if sim is None:
            raise ValueError("Named particle columns require a live sim view.")
        native = ParticleFamilyView(sim, family.star)
        # The fresh sample indexes the active view, including any nonstellar rows.
        rows = np.searchsorted(native.get_index_list(sim), stars["indices"])
        for key, name in names.items():
            check_field_names(name)
            result[key] = stored_field(native, name)[rows]
    return result


def _populations(
    stars: Mapping[str, Any], fields: tuple[str, ...], columns: Mapping[str, Any] | None, weight: str, time: Any
) -> dict[str, SimArray]:
    columns = dict(columns or {})
    wanted = set(fields) & {"age", "metallicity", "luminosity"}
    if weight not in ("mass", "luminosity"):
        raise ValueError("Use mass or luminosity weighting.")
    if weight == "luminosity":
        wanted.add(weight)
    if columns.keys() - {"age", "metallicity", "luminosity"}:
        raise ValueError("Supply age, metallicity or luminosity columns.")
    if "age" in wanted and "age" not in columns and time is not None:
        if stars["formation"] is None or stars["formation_kind"] != "time":
            raise ValueError("Age needs physical formation times or an explicit age column.")
        now = scalar_in_units(time, "Gyr", "time")
        birth = formation_coordinates(stars)
        columns["age"] = np.where(birth == formation_boundary(stars, now), 0.0, now - birth)
    output = {"mass": stars["mass"].in_units("Msol")}
    for key in wanted:
        if key not in columns:
            raise ValueError(f"Supply {key} in stellar row order.")
        column = columns[key]
        unit = {"age": "Gyr", "metallicity": "1"}.get(key, column.units if units.has_unit(column) else "1")
        data = physical(column, unit, key)
        if data.shape != (len(stars["ids"]),) or np.any(data < 0):
            raise ValueError(f"Supply one nonnegative {key} per stellar row.")
        output[key] = SimArray(data, unit)
    return output


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.divide(top, bottom, out=np.full_like(bottom, np.nan), where=bottom > 0)


def _velocity_maps(
    v: np.ndarray, pixels: np.ndarray, w: np.ndarray, flux: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pool the within-pixel and between-pixel velocity variance separately."""
    positive = w > 0
    mean, disp = grouped_velocity_moments(v[positive], pixels[positive], w[positive], flux.size)
    mean, disp = mean.reshape(flux.shape), disp.reshape(flux.shape)
    mean[flux == 0] = disp[flux == 0] = np.nan
    return gaussian_moments(flux, mean, disp, sigma)


def _maps(
    pixels: np.ndarray,
    shape: tuple[int, int],
    factors: np.ndarray,
    values: dict[str, SimArray],
    fields: tuple[str, ...],
    weight: str,
    los: np.ndarray,
    area: float,
    sigma: float,
    min_effective: float,
) -> dict[str, tuple[np.ndarray, Any]]:
    def deposit(amount: np.ndarray) -> np.ndarray:
        return np.asarray(np.bincount(pixels, weights=amount, minlength=shape[0] * shape[1]), dtype=float).reshape(
            shape
        )

    def blur(image: np.ndarray) -> np.ndarray:
        return gaussian_smooth(image, sigma=sigma) if sigma else image

    def column(key: str) -> np.ndarray:
        return np.asarray(values[key])

    output: dict[str, tuple[np.ndarray, Any]] = {}
    w = factors * column(weight)
    raw = deposit(w)
    flux = blur(raw)
    if "mass" in fields or "surface_density" in fields:
        mass = flux if weight == "mass" else blur(deposit(factors * column("mass")))
        output.update(mass=(mass, "Msol"), surface_density=(mass / area, "Msol kpc^-2"))
    if "luminosity" in fields:
        light = flux if weight == "luminosity" else blur(deposit(factors * column("luminosity")))
        output["luminosity"] = (light, values["luminosity"].units)
    for key in ("age", "metallicity"):
        if key in fields:
            output[key] = (_ratio(blur(deposit(w * column(key))), flux), values[key].units)
    if "velocity" in fields or "dispersion" in fields:
        mean, disp = _velocity_maps(los, pixels, w, raw, sigma)
        output.update(velocity=(mean, SPEED), dispersion=(disp, SPEED))
    if "effective_count" in fields or (min_effective and _INTENSIVE.keys() & output.keys()):
        effective = gaussian_effective_count(pixels, w, flux, sigma)
        output["effective_count"] = (effective, "1")
        below = effective < min_effective * (1.0 - 32 * np.finfo(float).eps)
        for key in _INTENSIVE.keys() & output.keys():
            output[key][0][below] = np.nan
    return output


def _blend(images: dict[str, ImageData], colors: Mapping[str, Any], field: str) -> MultibandImage:
    if field not in ("mass", "surface_density", "luminosity") or not colors:
        raise ValueError("Choose a mapped extensive quantity or surface_density and at least one colour.")
    rgb = np.zeros((*next(iter(images.values())).shape, 3))
    for name, color in colors.items():
        if f"{name}.{field}" not in images:
            raise ValueError(f"Map {name}.{field} before including it in the overlay.")
        c = physical(color, "1", "color")
        if c.shape != (3,) or np.any((c < 0) | (c > 1)):
            raise ValueError("Use linear RGB triples in [0, 1].")
        image = images[f"{name}.{field}"]
        rgb += image.data[..., None] * c
    return MultibandImage({key: image.with_data(rgb[..., i], label=key) for i, key in enumerate("RGB")})


def _detector(stars: Mapping[str, Any], camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Select the slab and assign a shared pixel and line-of-sight velocity to each visible star."""
    nx, ny = camera.resolution
    axes = np.stack((camera.horizontal, camera.vertical, camera.normal))
    size = np.array([np.ptp(np.asarray(e)) for e in camera.edges] + [camera.depth])
    position = physical(stars["position"], "kpc", "position")
    velocity = physical(stars["velocity"], SPEED, "velocity")
    if position.shape != (len(stars["ids"]), 3) or velocity.shape != position.shape:
        raise ValueError("Stellar positions and velocities must align with IDs.")
    pixel = point_pixels(position - camera.center, axes, size, nx, ny)
    rows = pixel < nx * ny
    area = size[0] * size[1] / (nx * ny)
    los = velocity[rows] @ camera.normal
    return rows, pixel[rows], los, area


def project_stars(source: StellarFeatures | StellarComponents, **options: Any) -> Observation:
    """Measure one view after checking the saved labels and stellar rows."""
    return _project(source, _sample(source), **options)


def _project(
    source: StellarFeatures | StellarComponents,
    sample: StellarFeatures,
    *,
    view: Any = "face-on",
    width: Any = None,
    depth: Any = None,
    resolution: Any = None,
    fields: str | Sequence[str] = ("surface_density",),
    components: str | Sequence[str] | None = None,
    soft: bool = False,
    columns: Mapping[str, Any] | None = None,
    time: Any = None,
    weight: str = "mass",
    sigma: float = 0,
    min_effective: float = 0,
    colors: Mapping[str, Any] | None = None,
    color_field: str = "surface_density",
    sim: SimSnap | None = None,
) -> Observation:
    """Measure an orthographic observation in the source chart using one point assignment."""
    stars, index = _expand(sample, sim)
    fields = _names(fields, "map fields")
    if set(fields).difference(_FIELDS):
        raise ValueError(f"Choose map fields from {_FIELDS}.")
    sigma = scalar_in_units(sigma, None, "sigma")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative in pixels.")
    min_effective = scalar_in_units(min_effective, None, "min_effective")
    if min_effective < 0:
        raise ValueError("min_effective must be nonnegative.")
    values = _populations(stars, fields, _live_columns(sim, stars, columns), weight, time)
    camera = _camera(sample.axis, stars, view, width, depth, resolution)
    nx, ny = camera.resolution
    rows, inside, los, area = _detector(stars, camera)
    images: dict[str, ImageData] = {}
    projections = []
    budget = {}
    light_budget = {}
    visible = {key: column[rows] for key, column in values.items()}

    def totals(column: str, factors: np.ndarray) -> SimArray:
        amount = factors * np.asarray(values[column])
        return SimArray([amount.sum(), amount[rows].sum(), amount[~rows].sum()], values[column].units)

    for name, weights in _channels(source, stars, index, components, soft):
        budget[name] = totals("mass", weights)
        if "luminosity" in values:
            light_budget[name] = totals("luminosity", weights)
        maps = _maps(inside, (ny, nx), weights[rows], visible, fields, weight, los, area, sigma, min_effective)
        for field in fields:
            key = f"{name}.{field}"
            array, unit = maps[field]
            images[key] = ImageData(
                array,
                x_edges=camera.edges[0],
                y_edges=camera.edges[1],
                units=units.Unit(unit),
                label=key,
                x_label="x" if isinstance(view, str) else "u",
                y_label={"face-on": "y", "edge-on": "z"}[view] if isinstance(view, str) else "v",
            )
            stat = _INTENSIVE.get(field, "effective_count" if field == "effective_count" else "sum")
            projections.append((key, stat, field, None if stat == "sum" else weight))
    bands = None if colors is None else _blend(images, colors, color_field)
    return Observation(
        images=images,
        projections=tuple(projections),
        geometry="stellar",
        camera=camera.to_dict(),
        bands=bands,
        transfer=None,
        coverage=None,
        transmittance=None,
        frame={
            "center": sample.center.copy(),
            "bulk_velocity": sample.bulk_velocity.copy(),
            "axis": sample.axis.copy(),
            "box_size": sample.box_size,
        },
        membership=_membership(source, stars),
        mass_budget=budget,
        luminosity_budget=light_budget,
        budget_columns=("total", "inside", "outside"),
        fields=fields,
        components=tuple(budget),
        soft=soft,
        weight=weight,
        time=None if time is None else SimArray(scalar_in_units(time, "Gyr", "time"), "Gyr"),
        sigma=sigma,
        min_effective=min_effective,
        colors=None if colors is None else dict(colors),
        color_field=color_field,
    )


def _frequency_quality(measured: FrequencyMap, count: int) -> np.ndarray:
    """Screen a cohort for reported conservation failures and ambiguous leading lines."""
    if measured.omega.shape != (count, 3):
        raise ValueError("Align all frequency rows with the supplied IDs.")
    good = np.ones(count, dtype=bool)
    for key, shape in (("conservation_ok", (count,)), ("possible_line_switch", (count, 3))):
        if key in measured:
            value = np.asarray(measured[key])
            if value.shape != shape or value.dtype.kind != "b":
                raise ValueError(f"Invalid frequency mask for {key}.")
            good &= value if value.ndim == 1 else ~value.any(axis=1)
    return good


def _frequency_columns(
    sample: StellarFeatures, names: tuple[str, ...], frequencies: FrequencyMap | tuple[Any, FrequencyMap]
) -> dict[str, Any]:
    ids, measured = (None, frequencies) if isinstance(frequencies, FrequencyMap) else frequencies
    if not isinstance(measured, FrequencyMap):
        raise TypeError("Supply a FrequencyMap or (orbit IDs, FrequencyMap).")
    keys = measured.get("ids", ids)
    if keys is None:
        raise ValueError("An anonymous frequency map requires explicit stellar IDs.")
    observed = integer_ids(keys, "stellar IDs", unique=True)
    if ids is not None and "ids" in measured and integer_ids(ids, "stellar IDs").tolist() != observed.tolist():
        raise ValueError("IDs disagree with the measured orbit order.")
    if measured.get("id_field", sample.id_field) != sample.id_field:
        raise ValueError("Mismatched ID namespace.")
    i, j = match_ids(sample.ids, keys)
    if len(j) != len(keys):
        raise ValueError("Every orbit needs one measured stellar ID.")
    good = _frequency_quality(measured, len(keys))[j]
    axes = ("omega_x", "omega_y", "omega_z")
    ratios = {
        "omega_x_over_z": ("ratios", 0),
        "omega_y_over_z": ("ratios", 1),
        "omega_phi_over_R": ("cylindrical_ratios", 0),
        "omega_z_over_R": ("cylindrical_ratios", 1),
    }
    columns = {}
    for key in names:
        if key in ratios:
            pair, index = ratios[key]
            if pair not in measured:
                continue
            values = np.asarray(measured[pair])[:, index]
        elif key in axes:
            values = np.asarray(measured.omega.in_units(FREQUENCY))[:, axes.index(key)]
        elif key in ("omega_R", "omega_phi") and key in measured:
            values = np.asarray(measured[key].in_units(FREQUENCY))
        else:
            continue
        if values.shape != (len(keys),):
            raise ValueError("Align all frequency rows with the supplied IDs.")
        data = np.full(len(sample.ids), np.nan)
        data[i[good]] = values[j[good]]
        columns[key] = data if key in ratios else SimArray(data, FREQUENCY)
    return columns


def _axes(sample: StellarFeatures, names: tuple[str, ...], frequencies: Any) -> dict[str, Any]:
    orbital = (
        "epsilon",
        "jp_over_jc",
        "energy_fraction",
        "jc",
        "energy",
        "circular_radius",
        "cylindrical_radius",
        "epsilon_local",
        "jz",
        "jp",
    )
    columns: dict[str, Any] = {key: sample[key] for key in names if key in orbital}
    if "radius" in names:
        columns["radius"] = SimArray(np.linalg.norm(physical(sample.position, "kpc", "position"), axis=1), "kpc")
    for i, key in enumerate(("jx", "jy", "j_cartesian_z")):
        if key in names:
            columns[key] = sample.j[:, i]
    if frequencies is not None:
        columns.update(_frequency_columns(sample, names, frequencies))
    if set(names).difference(columns):
        raise ValueError("Unknown orbital coordinate or missing ID-aligned frequencies.")
    return columns


def _auto_edges(values: np.ndarray, bins: int, *, pad_fraction: float = 0) -> np.ndarray:
    """Keep a numerically cold population on a strictly increasing grid."""
    if not len(values):
        return np.linspace(0.0, 1.0, bins + 1)
    lo, hi = float(values.min()), float(values.max())
    scale = max(abs(lo), abs(hi))
    if hi - lo <= 4 * bins * np.finfo(float).eps * scale:
        pad = 0.005 * scale if scale >= np.finfo(float).tiny else 0.5
    else:
        pad = (hi - lo) * pad_fraction
    return np.linspace(lo - pad, hi + pad, bins + 1)


def stellar_phase(
    source: StellarFeatures | StellarComponents,
    x: str = "epsilon",
    y: str = "energy_fraction",
    *,
    components: str | Sequence[str] | None = None,
    soft: bool = False,
    bins: Any = 96,
    frequencies: FrequencyMap | tuple[Any, FrequencyMap] | None = None,
    weight: str = "mass",
) -> dict[str, ImageData]:
    """Measure paired stellar coordinates on a common grid for every component.

    Parameters
    ----------
    source : StellarFeatures or StellarComponents
        Measured rows in their original frame.
    x, y : str, optional
        Choose radius, jz, jp, jx, jy, j_cartesian_z, epsilon,
        energy_fraction, jp_over_jc, energy, jc,
        circular_radius, cylindrical_radius and epsilon_local. Frequency axes include
        omega_x, omega_y, omega_z, omega_R, omega_phi, omega_x_over_z,
        omega_y_over_z, omega_phi_over_R or omega_z_over_R.
    components : str or sequence of str, optional
        One or more population names.
    soft : bool, default False
        Use conditional component weights including rejected proposals.
    bins : int or pair of arrays, default 96
        Common automatic resolution or explicit x and y edges in the axes' units.
    frequencies : FrequencyMap or pair, optional
        Identified frequency measurements or a pair (orbit IDs, FrequencyMap).
        Explicit IDs must agree with any recorded orbit order.
    weight : {"mass", "number"}, default "mass"
        Total Msol or effective particle count per cell.

    Returns
    -------
    dict of ImageData
        One [y, x] image per selected population with the original physical units.

    Notes
    -----
    Use finite pairs only. Omit unmeasured frequencies, conservation failures
    and flagged line switches. Pad a numerically cold axis by 0.5 percent
    on each side (0.5 at zero). Explicit edges include the last endpoint. No projection runs an
    orbit integrator. A frequency axis belongs to the supplied analysis frame.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> images = viz.stellar_phase(result, "jz", "energy", components="total")
    >>> assert images["total"].shape == (96, 96)
    """
    sample = _sample(source)
    if weight not in ("mass", "number"):
        raise ValueError("Supply mass or number weighting.")
    columns = _axes(sample, _names((x, y), "coordinate names"), frequencies)
    return _phase_images(source, sample, columns, x, y, bins, components, soft, weight)


def _phase_images(
    source: StellarFeatures | StellarComponents,
    sample: StellarFeatures,
    columns: Mapping[str, Any],
    x: str,
    y: str,
    bins: Any,
    components: Any,
    soft: bool,
    weight: str,
    *,
    domain: np.ndarray | None = None,
) -> dict[str, ImageData]:
    a, b = columns[x], columns[y]
    u, v = np.asarray(a), np.asarray(b)
    if u.shape != (len(sample.ids),) or v.shape != u.shape:
        raise ValueError("Align both stellar coordinates with the measured IDs.")
    use = np.isfinite(u) & np.isfinite(v)
    if domain is not None:
        use &= domain
    xu, yu = getattr(a, "units", None), getattr(b, "units", None)
    if isinstance(bins, (int, np.integer)) and not isinstance(bins, (bool, np.bool_)) and bins > 0:
        xe, ye = (
            _auto_edges(values[use], int(bins), pad_fraction=0.04 if domain is not None else 0) for values in (u, v)
        )
    elif isinstance(bins, (tuple, list)) and len(bins) == 2:
        xe, ye = (
            increasing_edges(physical(edges, unit if unit is not None else "1", name), name)
            for edges, unit, name in ((bins[0], xu, x), (bins[1], yu, y))
        )
        if min(len(xe), len(ye)) < 2:
            raise ValueError("Each phase plane axis requires at least two edges.")
    else:
        raise ValueError("Use a positive integer resolution or two edge vectors.")
    ix, xok = assign_intervals(u, xe[:-1], xe[1:])
    iy, yok = assign_intervals(v, ye[:-1], ye[1:])
    use &= xok & yok
    nx, ny = len(xe) - 1, len(ye) - 1
    pixels = ix[use] + nx * iy[use]
    mass = physical(sample.mass, "Msol", "mass")[use] if weight == "mass" else 1.0
    result = {}
    for name, factors in _channels(source, sample, None, components, soft):
        image = (
            np.bincount(pixels, weights=factors[use] * mass, minlength=nx * ny)
            .astype(float, copy=False)
            .reshape(ny, nx)
        )
        result[name] = ImageData(
            image,
            x_edges=xe,
            y_edges=ye,
            x_label=x,
            y_label=y,
            x_units=xu,
            y_units=yu,
            units=units.Unit("Msol" if weight == "mass" else "1"),
            label=name,
        )
    return result


def overview_data(
    source: StellarComponents,
    *,
    components: str | Sequence[str] | None,
    soft: bool,
    width: Any,
    resolution: int,
    sigma: float,
    min_effective: float,
    bins: int,
) -> tuple[dict[str, Observation], dict[str, ImageData], tuple[float, float]]:
    """Measure two registered views and three planes on a common finite cohort."""
    if not isinstance(source, StellarComponents):
        raise TypeError("Supply a measured StellarComponents result for a stellar overview.")
    sample = _sample(source)
    if not np.isfinite(sample.axis).all():
        raise ValueError("A resolved stellar axis is required. Use stellar_maps with an explicit camera.")
    if not isinstance(soft, bool):
        raise ValueError("soft must be Boolean.")
    if components is None:
        selected = tuple(k for k, m in source.masses(soft=soft).items() if float(m) > 0)
    else:
        selected = _names(components, "components")
    groups = ("total", *(name for name in selected if name != "total"))
    n = as_integer(resolution, "resolution", 2)
    bins = as_integer(bins, "bins", 1)
    radius = physical(sample.cylindrical_radius, "kpc", "cylindrical_radius")
    mass = np.asarray(sample.mass.in_units("Msol"))
    r50, r90 = (float(weighted_percentiles(radius, mass, q, method="inverted_cdf")) for q in (50, 90))
    if width is None:
        width = 2.4 * r90 if r90 > 0 else 30.0
    span = scalar_in_units(width, "kpc", "width")
    options: dict[str, Any] = {"components": groups, "soft": soft, "sigma": sigma, "min_effective": min_effective}
    h = (n + 1) // 2
    face = _project(source, sample, width=span, resolution=n, **options)
    edge = _project(
        source,
        sample,
        view="edge-on",
        width=(span, span * h / n),
        resolution=(n, h),
        fields=("surface_density", "velocity"),
        **options,
    )
    coordinates = ("epsilon", "energy_fraction", "jp_over_jc")
    columns = _axes(sample, coordinates, None)
    domain = np.logical_and.reduce([np.isfinite(columns[key]) for key in coordinates])
    planes = {
        f"phase.{x}.{y}": _phase_images(sample, sample, columns, x, y, bins, "total", False, "mass", domain=domain)[
            "total"
        ]
        for x, y in (("epsilon", "energy_fraction"), ("epsilon", "jp_over_jc"), ("jp_over_jc", "energy_fraction"))
    }
    return {"face": face, "edge": edge}, planes, (r50, r90)
