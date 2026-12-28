"""Integrate recorded velocity increments at their own event times, positions and masses."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.analysis.torque import _sum_xyz
from pynbodyext.kernels._orbit_units import SPEED, physical
from pynbodyext.util.arrays import array_unit_context, integer_ids, match_ids, scaled_values

from ._angular import MOMENTUM, _exact, channels


def _flags(value: Any, name: str, size: int, *, scalar: bool = False) -> np.ndarray:
    flags = np.asarray(value)
    if np.ma.is_masked(value) or flags.dtype.kind != "b" or not (flags.shape == (size,) or scalar and flags.ndim == 0):
        raise ValueError(f"Supply Boolean {name} for {size} entries.")
    return np.broadcast_to(flags, (size,)).copy()


class _KickLog:
    """One force channel, sorted into (t0, t1] slices before matching membership."""

    def __init__(self, data: Mapping[str, Any], times: np.ndarray, volume: bool) -> None:
        columns = {"time": "Myr", "mass": "Msol", "lever": "kpc", "delta_velocity": SPEED}
        required = columns.keys() | {"inside" if volume else "ids"}
        if not required.issubset(data) or data.keys() - required - {"complete"}:
            raise ValueError(f"Use kick fields {sorted(required)} and optional complete flags.")
        for key in columns:
            if not units.has_unit(data[key]):
                raise ValueError(f"Supply explicit units for kick {key}.")
        clock = data["time"]
        context: dict[str, float] = {}
        if physical(clock, "Myr", "time", context).ndim != 1:
            raise ValueError("Provide a vector of kick times.")
        # Convert the edges once into the event clock. A round trip through
        # Myr can move a kick at the endpoint or collapse adjacent times.
        epochs = array_unit_context(times, context)
        unit = epochs.units if units.has_unit(epochs) else units.Myr
        scale = unit.ratio(clock.units, **context)
        if scale > 1:
            # A large prefixed ratio can round just below an integer
            # (e.g. 1 Myr in kyr). Use the reciprocal of the smaller ratio.
            scale = 1.0 / clock.units.ratio(unit, **context)
        edges = scaled_values(np.asarray(epochs), scale)
        raw = np.asarray(clock)
        count = len(raw)
        self.order = np.argsort(raw, kind="stable")
        self.offsets = np.searchsorted(raw[self.order], edges, side="right")
        if self.offsets[0] or self.offsets[-1] != count:
            raise ValueError("Each kick time must follow the first output and be at or before the last.")
        mass = physical(data["mass"], "Msol", "mass")
        if mass.shape != (count,) or (mass < 0).any():
            raise ValueError("Supply a nonnegative mass at each kick.")
        lever = physical(data["lever"], "kpc", "lever")
        delta = physical(data["delta_velocity"], SPEED, "delta_velocity")
        if lever.shape != (count, 3) or delta.shape != (count, 3):
            raise ValueError("Supply xyz lever and delta_velocity at every kick.")
        self.values = mass[:, None] * np.cross(lever, delta)
        self.ids = None if volume else integer_ids(data["ids"], "ids")
        if self.ids is not None and len(self.ids) != count:
            raise ValueError("Provide as many ids as kick times.")
        self.inside = _flags(data["inside"], "inside", count) if volume else None
        n = len(times) - 1
        self.total = np.full((n, 3), np.nan)
        self.used = np.full(n, -1, dtype=int)
        self.events = np.diff(self.offsets)
        self.complete = _flags(data["complete"], "complete", n, scalar=True) if "complete" in data else None

    def measure(self, j: int, members: np.ndarray) -> None:
        rows = self.order[self.offsets[j] : self.offsets[j + 1]]
        if self.inside is not None:
            rows = rows[self.inside[rows]]
        elif self.ids is not None:
            _, matched = match_ids(_exact(members), _exact(self.ids[rows]))
            rows = rows[matched]
        self.used[j] = len(rows)
        self.total[j] = _sum_xyz(self.values[rows])


class Impulses:
    """Combine already integrated vectors with channels recorded as individual kicks."""

    def __init__(self, data: Mapping[str, Any] | None, times: np.ndarray, volume: bool) -> None:
        self.logs: dict[str, _KickLog] = {}
        self.coverage: dict[str, Any] = {}
        self.supported = np.ones(len(times) - 1, dtype=bool)
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise ValueError("Supply a mapping from channel names to impulses or kick records.")
        vectors = {k: v for k, v in data.items() if not isinstance(v, Mapping)}
        self.totals = channels(vectors, len(times) - 1, MOMENTUM)
        for name, value in data.items():
            if not isinstance(value, Mapping):
                continue
            if not isinstance(name, str) or not name.strip() or name in ("translation", "rotation", "mass", "boundary"):
                raise ValueError("A velocity kick requires a force channel name.")
            log = _KickLog(value, times, volume)
            self.logs[name] = log
            self.totals[name] = log.total
            self.coverage[name] = {"events": log.events, "used": log.used, "complete": log.complete}
            # An empty log alone cannot distinguish zero forcing from missing output.
            self.supported &= log.complete if log.complete is not None else log.events > 0
