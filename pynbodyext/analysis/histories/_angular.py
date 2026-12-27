"""Normalize tracked particles and force samples onto a physical snapshot axis."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.analysis.histories.trajectories import ParticleTrajectories, _timeline_values, particle_trajectories
from pynbodyext.analysis.torque import TORQUE, TorqueResult, _sum_xyz
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.kernels._orbit_units import SPEED, physical
from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.util._integers import is_integer
from pynbodyext.util.arrays import _id_array, match_ids, scalar_in_units

MOMENTUM = "Msol kpc km s^-1"


def times_myr(times: Any, snapshots: tuple[int, ...]) -> np.ndarray:
    if isinstance(times, Mapping):
        if not all(s in times for s in snapshots):
            raise ValueError("Supply times for every snapshot, including gaps.")
        t = np.array([scalar_in_units(times[s], "Myr", "times") for s in snapshots])
    elif isinstance(times, (tuple, list)):
        t = np.array([scalar_in_units(value, "Myr", "times") for value in times])
    else:
        t = physical(times, "Myr", "times")
    if (
        len(snapshots) < 2
        or t.shape != (len(snapshots),)
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(np.diff(t)).all()
    ):
        raise ValueError("Use at least two strictly increasing physical times.")
    return t


def series(value: Any, unit: str, name: str, n: int, *, matrix: bool = False) -> np.ndarray:
    """Broadcast a constant or require a complete sample per epoch."""
    array = physical(value, unit, name)
    tail = (3, 3) if matrix else (3,)
    if array.shape == tail:
        return np.broadcast_to(array, (n, *tail))
    if array.shape != (n, *tail):
        raise ValueError(f"Expected {name} with shape {tail} or {(n, *tail)}.")
    return array


def channels(data: Mapping[str, Any] | None, n: int, unit: str) -> dict[str, np.ndarray]:
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError("Supply a mapping from channel names to physical vectors.")
    output = {}
    for name, field in data.items():
        if not isinstance(name, str) or not name.strip() or name in ("translation", "rotation"):
            raise ValueError("Supply a distinct physical channel name outside translation and rotation.")
        if name == "boundary" and unit == TORQUE:
            raise ValueError("Supply surface rates through fluxes, or a recorded boundary impulse.")
        if not units.has_unit(field):
            raise ValueError(f"Supply explicit physical units for {name}.")
        values = physical(field, unit, name)
        if values.shape != (n, 3):
            raise ValueError(f"Expected {n} xyz vectors for {name}.")
        output[name] = values.copy()
    return output


def _exact(ids: np.ndarray) -> Any:
    """Keep large mixed integers exact through the shared matcher."""
    return tuple(ids.tolist()) if ids.dtype.kind == "O" else ids


def unique_ids(values: Any) -> np.ndarray:
    ids = _id_array(values, "ids")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Budget IDs must be unique.")
    return ids


def _same_origin(a: np.ndarray, b: np.ndarray, period: float | None) -> bool:
    """Allow continuous and wrapped representations of the same physical centre."""
    error = minimum_image(a - b, period)
    tolerance = 64 * np.finfo(float).eps * max(1.0, np.max(np.abs(a)), np.max(np.abs(b)), period or 0.0)
    return bool(np.all(np.abs(error) <= tolerance))


@dataclass
class Frame:
    """Observed members in the translating, non-rotating frame at one epoch."""

    ids: np.ndarray
    mass: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    gravity: np.ndarray
    period: float | None

    def angular(self) -> np.ndarray:
        return np.cross(self.position, self.velocity)

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mass @ self.position, self.mass @ self.velocity


def _validate_tracks(t: ParticleTrajectories) -> tuple[np.ndarray, np.ndarray]:
    """Check both axes before indexing and return unique IDs and measured velocities."""
    if t.velocity is None:
        raise ValueError(
            "Angular momentum budgets require measured velocity. Use ParticleSample(..., include_velocity=True)."
        )
    if not isinstance(t.id_field, str) or not t.id_field:
        raise ValueError("Supply the trajectory id_field.")
    ids = unique_ids(t.ids)
    if (
        not isinstance(t.snapshots, (tuple, list))
        or any(not is_integer(s, 0) for s in t.snapshots)
        or any(int(a) >= int(b) for a, b in pairwise(t.snapshots))
    ):
        raise ValueError("Trajectory snapshot numbers must be strictly increasing nonnegative integers.")
    shape = (len(t.snapshots), len(ids))
    if (
        any(not isinstance(items, (tuple, list)) or len(items) != shape[0] for items in (t.reasons, t.refs))
        or any(reason is not None and not isinstance(reason, str) for reason in t.reasons)
        or any(ref is not None and not isinstance(ref, SavedResultRef) for ref in t.refs)
    ):
        raise ValueError("Supply one frame status and reference per trajectory snapshot.")
    mass = t.fields.get("mass") if isinstance(t.fields, Mapping) else None
    if not isinstance(mass, np.ndarray) or mass.shape != shape:
        raise ValueError("Include a mass field in ParticleSample aligned with trajectory snapshots and IDs.")
    if (
        not isinstance(t.present, np.ndarray)
        or t.present.shape != shape
        or t.present.dtype.kind != "b"
        or np.ma.is_masked(t.present)
    ):
        raise ValueError("Supply a boolean presence mask without missing values aligned with snapshots and IDs.")
    for name, vectors in (("position", t.position), ("velocity", t.velocity)):
        if not isinstance(vectors, np.ndarray) or vectors.shape != (*shape, 3):
            raise ValueError(f"Align {name} vectors with trajectory snapshots and IDs.")
    return ids, t.velocity


class Samples:
    """Read one epoch at a time and retain timeline gaps and pinned receipts."""

    def __init__(self, source: Any, label: str | None, box_size: Any) -> None:
        self.tracks: ParticleTrajectories | None = None
        self.sources: tuple[str, ...] = ()
        self.frames: dict[int, Any] = {}
        self.reasons: tuple[str | None, ...]
        self.receipts: tuple[dict[str, Any] | None, ...]
        self.cohort: np.ndarray
        if isinstance(source, ParticleTrajectories):
            if label is not None:
                raise ValueError("A column label requires a StudyTable.")
            self.tracks = source
        else:
            if isinstance(source, Sequence) and not isinstance(source, str):
                source = dict(enumerate(source))
            frames, reasons, refs = _timeline_values(source, label)
            first = frames[min(frames)]
            if isinstance(first, TorqueResult):
                self.frames = frames
                self.snapshots = tuple(sorted(frames.keys() | reasons.keys()))
                self.reasons = tuple(reasons.get(s) for s in self.snapshots)
                self.receipts = tuple(
                    ref.as_dict() if (ref := refs.get(s)) is not None else None for s in self.snapshots
                )
                if first.ids is None:
                    raise ValueError("Measure GravitationalTorque with id_field to track particles.")
                self.id_field = first["id_field"]
                self.cohort = unique_ids(first.ids)
                self.sources = first.sources
                for value in frames.values():
                    if (
                        not isinstance(value, TorqueResult)
                        or value.sources != self.sources
                        or value.ids is None
                        or value.velocity is None
                        or value["id_field"] != self.id_field
                        or value["smooth"] != first["smooth"]
                    ):
                        raise ValueError("Use consistent torque sources, target IDs and velocity fields.")
                    if value["source_overlap"]:
                        raise ValueError("Overlapping gravity sources would count a contribution twice.")
            else:
                self.tracks = particle_trajectories(source, label)
        if self.tracks is not None:
            t = self.tracks
            self.cohort, self._track_velocity = _validate_tracks(t)
            self.snapshots = t.snapshots
            self.reasons = t.reasons
            self.receipts = tuple(ref.as_dict() if ref is not None else None for ref in t.refs)
            self.id_field = t.id_field
        self.periods = self._periods(box_size)

    def _periods(self, box_size: Any) -> np.ndarray | None:
        if self.tracks is not None:
            if box_size is None:
                return None
            n = len(self.snapshots)
            if np.ndim(box_size) == 0:
                lengths = np.full(n, scalar_in_units(box_size, "kpc", "box_size"))
            elif isinstance(box_size, (list, tuple)):
                lengths = np.array([scalar_in_units(x, "kpc", "box_size") for x in box_size])
            else:
                lengths = physical(box_size, "kpc", "box_size")
            if lengths.shape != (n,) or not np.all(lengths > 0):
                raise ValueError("Supply a positive box_size or one physical length per epoch.")
            return lengths
        if box_size is not None:
            raise ValueError("TorqueResult already specifies box_size.")
        wrapped = [frame["box_size"] is not None for frame in self.frames.values()]
        if not any(wrapped):
            return None
        if not all(wrapped):
            raise ValueError("Do not mix periodic and isolated torque samples.")
        periods = np.full(len(self.snapshots), np.nan)
        for i, snap in enumerate(self.snapshots):
            if snap in self.frames:
                periods[i] = scalar_in_units(self.frames[snap]["box_size"], "kpc", "box_size")
                if periods[i] <= 0:
                    raise ValueError("The recorded box_size must be positive.")
        return periods

    def gravity_metadata(self) -> tuple[dict[str, Any] | None, ...]:
        """Retain solver conventions and selection limits without retaining particle arrays."""
        if not self.sources:
            return ()
        fields = (
            "sources",
            "smooth",
            "source_count",
            "source_mass",
            "method",
            "kernel",
            "theta",
            "leaf_capacity",
            "multipole_order",
            "softening_range",
            "uncovered_sources",
            "uncovered_targets",
            "box_size",
            "compact",
        )
        return tuple(
            {key: self.frames[snap][key] for key in fields} if snap in self.frames else None for snap in self.snapshots
        )

    def centers(self, center: Any) -> np.ndarray:
        if self.tracks is not None:
            return series(np.zeros(3) if center is None else center, "kpc", "center", len(self.snapshots))
        path = None if center is None else series(center, "kpc", "center", len(self.snapshots))
        output = np.full((len(self.snapshots), 3), np.nan)
        for i, s in enumerate(self.snapshots):
            if s in self.frames:
                output[i] = physical(self.frames[s].center, "kpc", "center")
                if path is not None:
                    period = self.periods[i] if self.periods is not None else None
                    if not _same_origin(path[i], output[i], period):
                        raise ValueError("The supplied center must agree with each torque origin modulo the box.")
                    output[i] = path[i]
        return output

    def read(self, i: int, fixed: np.ndarray | None, center: np.ndarray, bulk: np.ndarray) -> Frame | None:
        if self.reasons[i] is not None:
            return None
        period = None if self.periods is None else self.periods[i]
        if self.tracks is not None:
            t = self.tracks
            mask = t.present[i]
            ids = self.cohort[mask]
            mass = physical(t.fields["mass"][i, mask], "Msol", "mass")
            r = minimum_image(physical(t.position[i, mask], "kpc", "position") - center, period)
            v = physical(self._track_velocity[i, mask], SPEED, "velocity")
            gravity = np.empty((0, len(ids), 3))
        else:
            value = self.frames[self.snapshots[i]]
            ids = unique_ids(value.ids)
            mass = physical(value.mass, "Msol", "mass")
            r = physical(value.position, "kpc", "position")
            v = physical(value.velocity, SPEED, "velocity")
            gravity = physical(value.torque, TORQUE, "torque")
        if (
            mass.shape != (len(ids),)
            or np.any(mass < 0)
            or r.shape != (len(ids), 3)
            or v.shape != r.shape
            or gravity.shape != (len(self.sources), len(ids), 3)
        ):
            raise ValueError("Expected aligned xyz samples, nonnegative masses and one torque per source.")
        if fixed is not None:
            rows, _ = match_ids(_exact(ids), _exact(fixed))
            ids, mass, r, v, gravity = ids[rows], mass[rows], r[rows], v[rows], gravity[:, rows]
        return Frame(ids, mass, r, v - bulk, gravity, period)


def changes(a: Frame, b: Frame, *, displacement_error: np.ndarray, boost: np.ndarray, surface: bool) -> dict[str, Any]:
    """Keep the full advective estimate independent of the endpoint membership change."""
    left, right = match_ids(_exact(a.ids), _exact(b.ids))
    jumps = 0
    if a.period is not None and b.period is not None:
        # Test fractional positions so changing physical periods do not fake a seam.
        delta = b.position[right] / b.period - a.position[left] / a.period
        jumps = int(np.any(np.abs(delta) >= 0.5, axis=1).sum())
    old = np.ones(len(a.ids), dtype=bool)
    new = np.ones(len(b.ids), dtype=bool)
    old[left] = new[right] = False
    j0, j1 = a.angular(), b.angular()
    mass_term = (b.mass[right] - a.mass[left]) @ ((j0[left] + j1[right]) * 0.5)
    if surface:
        # Continuous control-volume rates use the entire region at each endpoint.
        r0, p0 = a.moments()
        r1, p1 = b.moments()
        lever, momentum = 0.5 * (r0 + r1), 0.5 * (p0 + p1)
        gravity = 0.5 * (_sum_xyz(a.gravity) + _sum_xyz(b.gravity))
    else:
        # Entries and exits already carry their complete observed endpoint L.
        mean_mass = (a.mass[left] + b.mass[right]) * 0.5
        lever = mean_mass @ ((a.position[left] + b.position[right]) * 0.5)
        momentum = mean_mass @ ((a.velocity[left] + b.velocity[right]) * 0.5)
        gravity = 0.5 * (_sum_xyz(a.gravity[:, left]) + _sum_xyz(b.gravity[:, right]))
    return {
        "entered": int(new.sum()),
        "exited": int(old.sum()),
        "matched": len(left),
        "common_rows": left,
        "image_jumps": jumps,
        "incoming": b.mass[new] @ j1[new],
        "outgoing": a.mass[old] @ j0[old],
        "mass_change": mass_term,
        "translation": -np.cross(lever, boost) - np.cross(displacement_error, momentum),
        "gravity": gravity,
    }


def surface_rates(
    fluxes: Mapping[int, Any] | Sequence[Any] | StudyTable | None,
    label: str | None,
    samples: Samples,
    centers: np.ndarray,
    bulk: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = len(samples.snapshots)
    verified = np.zeros(n, dtype=bool)
    if fluxes is None:
        return {}, {"surface_verified": verified, "surface_coverage": {}, "surface_receipts": (), "surface_reasons": ()}
    if isinstance(fluxes, Sequence):
        if isinstance(fluxes, str) or len(fluxes) != n:
            raise ValueError("Supply one surface measurement or None per epoch.")
        fluxes = dict(zip(samples.snapshots, fluxes, strict=True))
    values, reasons, refs = _timeline_values(fluxes, label, allow_empty=True)
    if not samples.snapshots or not set(samples.snapshots).intersection(values.keys() | reasons.keys()):
        raise ValueError("Surface snapshots must correspond to the particle timeline.")
    if not all(isinstance(value, Mapping) and "angular_momentum" in value for value in values.values()):
        raise ValueError("Supply angular_momentum fluxes at each available epoch.")
    names = {"angular_momentum": "boundary", "pressure_torque": "pressure", "magnetic_torque": "magnetic"}
    fields = [key for key in names if key == "angular_momentum" or any(key in item for item in values.values())]
    rates = {names[k]: np.full((n, 3), np.nan) for k in fields}
    coverage = {key: np.full(n, np.nan) for key in fields}
    for i, snap in enumerate(samples.snapshots):
        if snap not in values or samples.reasons[i] is not None:
            continue
        data = values[snap]
        if data.get("closed") and not data.get("outward"):
            raise ValueError("Use outward normals on a closed control volume.")
        period = None if samples.periods is None else samples.periods[i]
        origin = physical(data.get("center", data["angular_momentum"].get("center", np.zeros(3))), "kpc", "center")
        if origin.shape != (3,) or not _same_origin(origin, centers[i], period):
            raise ValueError("Surface and particle center must agree modulo the box.")
        velocity = physical(
            data.get("frame_velocity", data["angular_momentum"].get("frame_velocity", np.zeros(3))),
            SPEED,
            "frame_velocity",
        )
        if velocity.shape != (3,) or not np.allclose(velocity, bulk[i], rtol=2e-13, atol=1e-13):
            raise ValueError("Surface and particle frame_velocity must agree.")
        verified[i] = data.get("closed", False) and data.get("outward", False)
        for key in fields:
            if key not in data:
                continue
            net = data[key]["net"]
            if np.shape(data[key].get("valid")) == (0,):
                continue
            fraction = scalar_in_units(data[key]["coverage"], None, "coverage")
            if not units.has_unit(net) or np.shape(net) != (3,) or not 0 <= fraction <= 1:
                raise ValueError("Expected a physical net xyz vector and face coverage between zero and one.")
            coverage[key][i] = fraction
            if fraction > 0:
                rates[names[key]][i] = physical(net, TORQUE, key) * (-1 if key == "angular_momentum" else 1)
    receipts = tuple(ref.as_dict() if (ref := refs.get(s)) is not None else None for s in samples.snapshots)
    return rates, {
        "surface_verified": verified,
        "surface_coverage": coverage,
        "surface_receipts": receipts,
        "surface_reasons": tuple(None if s in values else reasons.get(s, "missing") for s in samples.snapshots),
    }
