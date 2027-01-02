"""Batched reuse of the orbit engine with per-column failure isolation and time reduction."""

from __future__ import annotations

import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.orbits import OrbitTrack, PreparedOrbitField, figure_vectors, integrate_orbit, orbit_settings
from pynbodyext.analysis.potential import PotentialModel, _CompiledPotential
from pynbodyext.kernels import circularity
from pynbodyext.kernels.orbit_occupation import coverage, strata, time_measure
from pynbodyext.kernels.orbit_units import ENERGY, FREQUENCY, MOMENTUM, TIME, physical
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

from .starts import OrbitStarts, field_identity, orbit_starts
from .storage import signature, store_blocks

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from pynbodyext.calculate.store.measurements import Measurement
    from pynbodyext.products.orbit_blocks import Block


def _ordered(work: Callable[..., Any], chunks: Iterable[slice], workers: int) -> Iterator[Any]:
    """Bound the number of live batches even on Python versions with eager executor.map."""
    if workers == 1:
        yield from map(work, chunks)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue: deque[Any] = deque()
        for rows in chunks:
            queue.append(pool.submit(work, rows))
            if len(queue) == workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def _integrate(
    field: PreparedOrbitField, starts: OrbitStarts, rows: slice, options: dict[str, Any]
) -> Iterator[tuple[slice, OrbitTrack | str]]:
    """A grid exit by one tracer must not discard unrelated columns in its batch."""
    try:
        track = integrate_orbit(field, starts.position[rows], starts.velocity[rows], **options)
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        if "outside" in message.lower() and "domain" in message.lower():
            reason = "outside_field"
        elif message.startswith("Non-finite trajectory"):
            reason = "nonfinite"
        elif message.startswith("Adaptive integration failed"):
            reason = "adaptive_failure"
        else:
            raise
        if rows.stop - rows.start == 1:
            yield rows, reason
        else:
            mid = (rows.start + rows.stop) // 2
            yield from _integrate(field, starts, slice(rows.start, mid), options)
            yield from _integrate(field, starts, slice(mid, rows.stop), options)
    else:
        yield rows, track


def _diagnostics(n: int) -> dict[str, Any]:
    def empty(*shape: int) -> np.ndarray:
        return np.full((n, *shape), np.nan)

    return {
        "reason": np.full(n, "ok", dtype="U24"),
        "energy": empty(),
        "jacobi": empty(),
        "max_absolute_error": empty(),
        "max_relative_error": empty(),
        "mean_radius": empty(),
        "min_radius": empty(),
        "max_radius": empty(),
        "mean_lz": empty(),
        "circularity": empty(),
        "epsilon": empty(),
        "cycles": empty(3),
        "family": np.full(n, "unclassified", dtype="U12"),
        "diffusion": empty(),
        "omega": empty(3),
        "possible_line_switch": np.zeros(n, dtype=bool),
        "force_evaluations": np.zeros(n, dtype=int),
        "accepted_steps": np.zeros(n, dtype=int),
        "min_step": empty(),
        "max_step": empty(),
    }


def _summarize(
    data: dict[str, Any], rows: slice, track: OrbitTrack, dwell: np.ndarray, controls: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(track.time)
    omega, phase = float(track.pattern_speed), float(track.phase)
    q, v = (figure_vectors(np.asarray(a), t[:, None], omega, phase) for a in (track.position, track.velocity))
    for key, value in coverage(q, v, dwell).items():
        data[key][rows] = value
    if "potential_quality" in data:
        data["in_sample_bounds"][rows] = track.in_sample_bounds
    for key in ("energy", "jacobi"):
        data[key][rows] = np.asarray(track[key])[0]
    for key in ("max_absolute_error", "max_relative_error", "force_evaluations"):
        data[key][rows] = np.asarray(track[key])
    if "accepted_dt" in track:
        step = np.abs(np.asarray(track.accepted_dt))
        data["accepted_steps"][rows] = len(step)
        data["min_step"][rows], data["max_step"][rows] = step.min(), step.max()
    else:
        data["accepted_steps"][rows] = track.steps
        data["min_step"][rows] = data["max_step"][rows] = abs(float(track.dt))
    if controls["classify"] and len(t) >= 32:
        fm = track.frequency_map(
            classify=True,
            n_terms=2,
            bar_angle=controls["bar_angle"],
            max_drift=controls["max_drift"] if controls["max_drift"] is not None else 1e-3,
        )
        for key in (
            "family",
            "diffusion",
            "omega",
            "circulation_axis",
            "circulation",
            "axis_ratio",
            "major_axis_angle",
            "diffusion_by_axis",
        ):
            data[key][rows] = np.asarray(fm[key])
        data["possible_line_switch"][rows] = fm.possible_line_switch.any(axis=1)
    status = data["reason"][rows]
    status[data["cycles"][rows].max(axis=1) < controls["min_cycles"]] = "short_baseline"
    if controls["max_drift"] is not None:
        drift = data["max_relative_error"][rows]
        status[~np.isfinite(drift)] = "undefined_drift"
        status[drift > controls["max_drift"]] = "invariant_drift"
    if controls["escape_radius"] is not None:
        status[data["max_radius"][rows] > controls["escape_radius"]] = "escape_radius"
    data["family"][rows][status != "ok"] = "unclassified"
    return q, v


def _finish(record: Measurement, potential: Any, field: PreparedOrbitField | None) -> None:
    record["valid"] = record["reason"] == "ok"
    if "circulation_axis" in record:
        record["circulation_axis"][~record["valid"]] = ""
        record["major_axis_angle"] = SimArray(record["major_axis_angle"], "rad")
    record["effective_cycles"] = np.max(record["cycles"], axis=1)
    if isinstance(potential, _CompiledPotential):
        potential = potential.source_model()
    if isinstance(potential, PotentialModel) and not record["integration"]["pattern_speed"] and field is not None:
        # The same unique stable branch in the azimuthal average as StellarFeatures.
        limits = circularity.domain(potential.components)
        axis = np.array([0.0, 0.0, 1.0])
        r = record["mean_radius"]
        grid = circularity.radial_grid(r[np.isfinite(r)], limits, axis)

        def evaluate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            phi, force = field.evaluate(points.reshape(-1, 3))
            return phi.reshape(points.shape[:-1]), force.reshape(points.shape)

        curve = circularity.sample_curve(
            evaluate, axis, grid, max(64, 2 * circularity.angular_order(potential.components) + 1), limits
        )
        jc, rc, _, _ = circularity.lookup(curve, record["energy"], r)
        record["epsilon"] = record["mean_lz"] / jc
        if "potential_quality" in record:
            bounds = record["potential_quality"]["sample_bounds_kpc"]
            record["circle_in_sample_bounds"] = circularity.sampled_circles(rc, axis, bounds)
    for key, unit in (
        ("energy", ENERGY),
        ("jacobi", ENERGY),
        ("max_absolute_error", ENERGY),
        ("mean_radius", "kpc"),
        ("min_radius", "kpc"),
        ("max_radius", "kpc"),
        ("mean_lz", MOMENTUM),
        ("min_step", TIME),
        ("max_step", TIME),
        ("omega", FREQUENCY),
    ):
        record[key] = SimArray(record[key], unit)
    names, counts = np.unique(record["reason"], return_counts=True)
    record["status_counts"] = dict(zip(names.tolist(), counts.tolist(), strict=True))
    names, counts = np.unique(record["family"][record["valid"]], return_counts=True)
    record["family_counts"] = dict(zip(names.tolist(), counts.tolist(), strict=True))


def occupation_settings(
    max_samples: int | None,
    seed: int,
    max_drift: Any,
    min_cycles: Any,
    escape_radius: Any,
    classify: bool,
    bar_angle: Any,
) -> dict[str, Any]:
    """Validate controls shared by the detached and calculator reductions."""
    limit = None if max_samples is None else as_integer(max_samples, "max_samples")
    radius = None if escape_radius is None else scalar_in_units(escape_radius, "kpc", "escape_radius")
    drift = None if max_drift is None else scalar_in_units(max_drift, None, "max_drift")
    cycles = scalar_in_units(min_cycles, None, "min_cycles")
    angle = scalar_in_units(bar_angle, "rad", "bar_angle")
    if (radius is not None and radius <= 0) or (drift is not None and drift < 0) or cycles < 0:
        raise ValueError("Require positive escape_radius and nonnegative max_drift and min_cycles.")
    if not isinstance(classify, bool) or (angle and not classify):
        raise ValueError("bar_angle applies only with classify=True.")
    return {
        "max_samples": limit,
        "seed": as_integer(seed, "seed", 0),
        "max_drift": drift,
        "min_cycles": cycles,
        "escape_radius": radius,
        "classify": classify,
        "bar_angle": angle,
    }


def _track_recipe(track: OrbitTrack) -> dict[str, Any]:
    return orbit_settings(
        dt=track.dt,
        steps=track.steps,
        stride=track.stride,
        method=track.method,
        pattern_speed=track.pattern_speed,
        phase=track.phase,
        start=track.time[0],
        rtol=track.get("rtol"),
        atol=track.get("atol"),
    )


def _launch_recipe(
    potential: Any, starts: OrbitStarts, field_id: str | None, options: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """Preserve the energy surface and the epoch used at launch."""
    field_id = field_identity(potential, field_id)
    if "rotation" in starts.settings:
        if starts.settings["field"] != field_id:
            raise ValueError("Launch and integration must share the same potential.")
        for key, value in zip(("pattern_speed", "phase", "start"), starts.settings["rotation"], strict=True):
            options.setdefault(key, value)
    opts = orbit_settings(**options)
    motion = tuple(opts[k] for k in ("pattern_speed", "phase", "start"))
    if starts.settings.get("rotation", motion) != motion:
        raise ValueError("Launch and integration must share the same rotating frame.")
    return opts, field_id


def _verify_launch(starts: OrbitStarts, data: dict[str, Any]) -> None:
    if "energy" in starts.settings:
        # A stateful callback can change even when its name does not.
        levels = starts.settings["energy"][starts.parent]
        initial = data["jacobi"]
        scale = np.maximum.reduce(
            [
                np.ones(len(initial)),
                np.abs(levels),
                np.abs(data["energy"]),
                np.sum(np.asarray(starts.velocity) ** 2, axis=1),
            ]
        )
        if np.any(np.abs(levels - initial) > 1.0e-10 * scale):
            raise ValueError("Initial Jacobi integral differs from the launch surface. Check the field.")


def reduce_library(
    record: Measurement,
    potential: Any,
    starts: OrbitStarts | None,
    options: dict[str, Any],
    *,
    max_samples: int | None,
    seed: int,
    max_drift: Any,
    min_cycles: Any,
    escape_radius: Any,
    classify: bool,
    bar_angle: Any,
    batch_size: int,
    workers: int,
    backend: str,
    field_id: str | None,
    path: str | Path | None,
) -> None:
    """Fill one detached record from either measured tracks or ordered integration batches."""
    controls = occupation_settings(max_samples, seed, max_drift, min_cycles, escape_radius, classify, bar_angle)
    batch = as_integer(batch_size, "batch_size")
    workers = as_integer(workers, "workers")
    field = None
    if isinstance(potential, OrbitTrack):
        if options or backend != "auto" or field_id is not None or workers != 1:
            raise ValueError("A measured track already specifies its field sampling and integration.")
        track = potential
        opts = _track_recipe(track)
        if starts is None:
            starts = orbit_starts(track.position[0], track.velocity[0])
        elif not isinstance(starts, OrbitStarts) or any(
            not np.array_equal(starts[key], track[key][0]) for key in ("position", "velocity")
        ):
            raise ValueError("Provenance must match the ordered initial conditions in the track.")
        if (
            "rotation" in starts.settings
            and tuple(opts[k] for k in ("pattern_speed", "phase", "start")) != starts.settings["rotation"]
        ):
            raise ValueError("Launch and measured track must share the same rotating frame.")
        time = physical(track.time, TIME, "time")
        field_id = "track"
        batch = len(starts.position)
    else:
        if not isinstance(starts, OrbitStarts):
            raise TypeError("Provide orbit_starts(...) or start_space(...) with the field.")
        opts, field_id = _launch_recipe(potential, starts, field_id, options)
        field = PreparedOrbitField(potential, backend=backend)
        time = opts["start"] + opts["dt"] * np.arange(0, opts["steps"] + 1, opts["stride"])

    def work(rows: slice) -> list[tuple[slice, OrbitTrack | str]]:
        if field is None:
            return [(rows, track)]
        return list(_integrate(field, starts, rows, opts))

    record.update(
        starts=starts,
        integration=opts,
        controls=controls,
        field_id=field_id,
        requested_backend=backend,
        backend=field.backend if field is not None else track.get("backend", "track"),
        component_backends=field.component_backends if field is not None else track.get("component_backends", ()),
        time=SimArray(time, TIME),
        batch_size=batch,
    )
    _reduce(record, potential, field, workers, work, path)


def _reduce(
    record: Measurement,
    potential: Any,
    field: PreparedOrbitField | None,
    workers: int,
    work: Callable[[slice], list[tuple[slice, OrbitTrack | str]]],
    path: str | Path | None,
) -> None:
    """Use the identical quadrature for detached tracks and newly integrated batches."""
    starts: OrbitStarts = record["starts"]
    controls, opts = record["controls"], record["integration"]
    time, batch = np.asarray(record["time"]), record["batch_size"]
    n = len(starts.position)
    dwell = time_measure(time)
    k = min(len(time), controls["max_samples"] or len(time))
    rng = np.random.default_rng(controls["seed"])
    data = _diagnostics(n)
    decision = field.potential_quality if field is not None else potential.get("potential_quality")
    if decision is not None:
        # Keep the fit decision distinct from numerical trajectory validity.
        # Failed integrations have no covered path. Successful ones carry
        # coverage over all saved times, before any occupation subsampling.
        data.update(potential_quality=dict(decision), in_sample_bounds=np.zeros(n, dtype=bool))
    if controls["classify"]:
        data.update(
            circulation_axis=np.full(n, "", dtype="U1"),
            circulation=np.full((n, 3), np.nan),
            axis_ratio=np.full(n, np.nan),
            major_axis_angle=np.full(n, np.nan),
            diffusion_by_axis=np.full((n, 3), np.nan),
        )
    record.update(
        starts_signature=signature(starts),
        duration=SimArray(abs(time[-1] - time[0]), TIME),
        dwell=np.full(k, 1 / k) if k < len(time) else dwell,
        sampled=k < len(time),
        frame="figure axes, inertial velocity",
        invariant="jacobi" if opts["pattern_speed"] else "energy",
        n_columns=n,
        orbit_index=np.arange(n),
        **data,
    )

    def blocks() -> Iterator[Block]:
        # DOP853 scales the error over a batch. Keep terminal groups after failure isolation.
        adaptive_stops: list[int] = []
        phases = hashlib.sha256()
        indices = hashlib.sha256()
        chunks = (slice(i, min(n, i + batch)) for i in range(0, n, batch))
        for group in _ordered(work, chunks, workers):
            for rows, result in group:
                if field is not None and opts["method"] == "dop853":
                    adaptive_stops.append(rows.stop)
                size = rows.stop - rows.start
                samples = np.full((size, k, 6), np.nan)
                arrays = {"phase": samples}
                if k < len(time):
                    take = strata(dwell, size, k, rng)
                    arrays["index"] = take
                    indices.update(take.data)
                if isinstance(result, str):
                    data["reason"][rows] = result
                else:
                    q, v = _summarize(data, rows, result, dwell, controls)
                    for points, offset in ((q, 0), (v, 3)):
                        values = points[take, np.arange(size)[:, None]] if k < len(time) else points.swapaxes(0, 1)
                        samples[..., offset : offset + 3] = values
                phases.update(samples.data)
                yield rows, arrays
        record["adaptive_batch_stops"] = tuple(adaptive_stops)
        _finish(record, potential, field)
        _verify_launch(starts, data)
        # Include realised samples for callable fields and adaptive ensemble dependence.
        record["signature"] = signature(
            record["field_id"],
            record["backend"],
            record["component_backends"],
            record["adaptive_batch_stops"],
            record["starts_signature"],
            opts,
            controls,
            time,
            data,
            phases.hexdigest(),
            indices.hexdigest(),
        )

    store_blocks(record, blocks(), path)
