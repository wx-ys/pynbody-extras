"""Sample matched particle tracks for display in a common physical frame."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.imaging.volume._time import _explicit, _gyr
from pynbodyext.util.arrays import array_unit_source, integer_ids, scalar_in_units
from pynbodyext.util.camera import _coordinates

__all__ = ["ParticleMotion"]


@dataclass
class _Rows:
    ids: np.ndarray
    order: np.ndarray
    pos: np.ndarray
    vel: np.ndarray | None
    fields: dict[str, np.ndarray]
    family: str | None


def _read(source: Any, id_field: str, fields: dict[str, str], hermite: bool) -> _Rows:
    if callable(source):
        source = source()
    family = None
    if isinstance(source, SimSnap):
        families = source.families()
        if len(families) > 1:
            raise ValueError("Select one particle family per motion sequence.")
        if families:
            family = str(families[0])
    elif not isinstance(source, Mapping):
        raise TypeError("Supply a particle family, a field mapping or a ParticleSample result.")

    sample = isinstance(source, Mapping) and "position" in source and "ids" in source
    present: Any = slice(None)
    ids = integer_ids(source["ids" if sample else id_field], id_field)
    n = len(ids)
    if sample:
        if source["id_field"] != id_field:
            raise ValueError("ParticleSample and motion must use the same id_field.")
        present = np.asarray(source["present"])
        if present.shape != (n,) or present.dtype.kind != "b" or np.ma.is_masked(source["present"]):
            raise ValueError("Supply a Boolean present mask for every sampled ID.")
        ids = ids[present]
    # Never promote mixed signed and unsigned integer IDs to float64.
    if ids.dtype.kind == "O":
        if not ids.size or (ids.min() >= 0 and ids.max() < 2**64):
            ids = ids.astype(np.uint64)
        elif ids.min() >= -(2**63) and ids.max() < 2**63:
            ids = ids.astype(np.int64)
    ids = ids.copy()
    order = np.argsort(ids)
    if np.any(ids[order[1:]] == ids[order[:-1]]):
        raise ValueError("Present particle IDs must be unique within each frame.")

    def column(value: Any, name: str, unit: str, *, vector: bool = False) -> np.ndarray:
        if np.ma.is_masked(value):
            raise ValueError(f"Masked {name} requires an explicit particle selection.")
        value = array_unit_source(value)
        raw = np.asarray(value)
        if raw.shape != ((n, 3) if vector else (n,)) or raw.dtype.kind not in "iuf":
            raise ValueError(f"Supply one real {'xyz vector' if vector else 'scalar'} per ID for {name}.")
        numbers = raw[present].astype(float, copy=True)
        if units.has_unit(value):
            numbers *= value.units.ratio(unit, **value.conversion_context())
        if not np.isfinite(numbers).all():
            raise ValueError(f"Present particles must have finite {name}.")
        return numbers

    pos = column(source["position" if sample else "pos"], "pos", "kpc", vector=True)
    vel = None
    if hermite:
        vel = column(source["velocity" if sample else "vel"], "vel", "km s^-1", vector=True)
        vel *= units.Unit("km s^-1").ratio("kpc Gyr^-1")
    values = source["fields"] if sample else source
    return _Rows(ids, order, pos, vel, {name: column(values[name], name, u) for name, u in fields.items()}, family)


@dataclass
class _Match:
    left: np.ndarray
    right: np.ndarray
    gone: np.ndarray
    new: np.ndarray


def _match(a: _Rows, b: _Rows, fade: bool) -> _Match:
    dtype = np.result_type(a.ids.dtype, b.ids.dtype)
    if dtype.kind == "f":
        dtype = np.dtype(object)
    ids = a.ids.astype(dtype, copy=False)
    ordered = b.ids[b.order].astype(dtype, copy=False)
    indices = np.searchsorted(ordered, ids)
    shared = indices < len(ordered)
    shared[shared] = ordered[indices[shared]] == ids[shared]
    i = np.flatnonzero(shared)
    j = b.order[indices[i]]
    if not fade:
        return _Match(i, j, i[:0], j[:0])
    added = np.ones(len(b.ids), dtype=bool)
    added[j] = False
    return _Match(i, j, np.flatnonzero(~shared), np.flatnonzero(added))


def _mix(a: _Rows, b: _Rows, pair: _Match, f: float, dt: float, box: np.ndarray | None) -> dict[str, np.ndarray]:
    i, j, gone, new = pair.left, pair.right, pair.gone, pair.new

    def join(common: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        if not (len(gone) or len(new)):
            return common
        dtype = np.result_type(start.dtype, end.dtype)
        if start.dtype.kind in "iu" and dtype.kind == "f":
            dtype = np.dtype(object)
        return np.concatenate((common, start[gone], end[new]), dtype=dtype)

    origin, target = a.pos[i], b.pos[j]
    if box is not None:
        # Adding 0.5 before rounding can flip a step just short of half a
        # period. Compare the signed remainder directly, resolving ties to -L/2.
        step = np.fmod(target - origin, box)
        half = box * 0.5
        np.subtract(step, box, out=step, where=step >= half)
        np.add(step, box, out=step, where=step < -half)
        target = origin + step
    if a.vel is not None and b.vel is not None:
        w = f**2 * (3 - 2 * f)
        pos = (1 - w) * origin + w * target + dt * f * (1 - f) * ((1 - f) * a.vel[i] - f * b.vel[j])
    else:
        pos = (1 - f) * origin + f * target

    result = {
        "iord": join(a.ids[i], a.ids, b.ids),
        "pos": join(pos, a.pos, b.pos),
        "motion_weight": np.concatenate((np.ones(len(i)), np.full(len(gone), 1 - f), np.full(len(new), f))),
    }
    for name, left in a.fields.items():
        right = b.fields[name]
        result[name] = join((1 - f) * left[i] + f * right[j], left, right)
    return result


class ParticleMotion:
    """Interpolate matching particle IDs at physical times for display.

    Use one stable ID namespace in a common physical position and velocity
    frame. Prepare each family separately. Changing gas cells can split or
    merge, and a shared ID alone cannot establish their material history.

    Parameters
    ----------
    snapshots : iterable of (time, source)
        Strictly increasing times in Gyr paired with particle families, column
        mappings, ParticleSample results or zero-argument loaders. Supply pos
        in kpc with shape (N, 3) and unique integer IDs. Hermite requires vel
        in km/s in the same frame, with shape (N, 3).
    fields : mapping of str to str, optional
        Extra scalar columns and target units. Bare inputs already use these
        units. Include {"mass": "Msol"} for the default particle intensity.
    method : {"linear", "hermite"}, default "linear"
        Interpolate positions linearly or use endpoint velocities as slopes
        of a cubic Hermite polynomial. Selected scalars always vary linearly.
    boxsize : quantity or xyz triple, optional
        Fixed positive physical periods in kpc. Omit for open boundaries.
    id_field : str, default "iord"
        Input identifier column. The output always uses iord.
    missing : {"drop", "fade"}, default "drop"
        Between epochs omit one-sided IDs, or hold each in place and change
        its motion_weight. Use weight="motion_weight" in viz.particles.

    Returns
    -------
    ParticleMotion
        A replayable sampler. Use at for a single preview or frames to reuse
        adjacent inputs and ID matches across a sequence.

    See Also
    --------
    pynbodyext.properties.ParticleSample : Sample specific IDs with a presence mask.
    particles : Configure a coloured particle preview from a sampled mapping.
    VolumeSequence : Render volume snapshots and blend linear images.

    Notes
    -----
    Only adjacent epochs participate. Shortest steps assume displacements
    below half a period per axis. Half-period ties take the negative direction.
    All periodic outputs wrap to [0, boxsize). Velocities must be derivatives
    of the supplied physical coordinates. Cubics can overshoot. No dynamical
    evolution, gas ancestry or mass conservation is inferred.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> a = {"iord": [7], "pos": [[9, 0, 0]]}
    >>> b = {"iord": [7], "pos": [[1, 0, 0]]}
    >>> motion = viz.ParticleMotion([(0, a), (1, b)], boxsize=10)
    >>> assert motion.at("500 Myr")["pos"].tolist() == [[0.0, 0.0, 0.0]]
    """

    def __init__(
        self,
        snapshots: Iterable[tuple[Any, Any]],
        *,
        fields: Mapping[str, str] | None = None,
        method: str = "linear",
        boxsize: Any = None,
        id_field: str = "iord",
        missing: str = "drop",
    ) -> None:
        if method not in ("linear", "hermite") or missing not in ("drop", "fade"):
            raise ValueError("Choose linear or hermite motion and drop or fade missing IDs.")
        if not isinstance(id_field, str) or not id_field or id_field in ("pos", "vel", "motion_weight"):
            raise ValueError("Supply a distinct nonempty id_field.")
        if fields is not None and (
            not isinstance(fields, Mapping)
            or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in fields.items())
            or set(fields).intersection(("pos", "vel", "iord", id_field, "motion_weight"))
        ):
            raise ValueError("Map additional scalar fields to physical units.")
        self._fields = dict(fields or {})
        self._id_field = id_field
        self._hermite = method == "hermite"
        self._fade = missing == "fade"
        self._box = None if boxsize is None else _coordinates(boxsize, "kpc")
        if self._box is not None and (self._box.shape not in ((), (3,)) or np.any(self._box <= 0)):
            raise ValueError("Supply a positive boxsize or xyz triple.")
        epochs: list[float] = []
        self._sources = []
        for time, source in snapshots:
            t = scalar_in_units(_gyr(time), "Gyr", "time")
            if epochs and not 0 < t - epochs[-1] < np.inf:
                raise ValueError("Snapshot times must be strictly increasing with finite spacing.")
            epochs.append(t)
            self._sources.append(source)
        if not epochs:
            raise ValueError("Supply at least one snapshot time.")
        self._epochs = tuple(epochs)

    def at(self, time: Any) -> dict[str, np.ndarray]:
        """Sample one time in Gyr within the input interval, returning a detached display mapping.

        See frames for column order, units and the missing-ID policy.
        """
        return next(self.frames([time]))

    def frames(self, times: Iterable[Any]) -> Iterator[dict[str, np.ndarray]]:
        """Stream display mappings at increasing physical times in Gyr.

        Parameters
        ----------
        times : iterable
            Output times in the closed input interval. Validated before loading sources.

        Yields
        ------
        dict
            Detached iord, pos in kpc, motion_weight and the requested scalar columns.
            Exact epochs retain present rows in source order. Other samples use
            matched rows in left order, then fading left-only and right-only rows.
            An empty match returns zero rows. At most two loaded epochs are cached.
        """
        ticks = tuple(_explicit(self._epochs, times))
        rows: dict[int, _Rows] = {}
        family = None
        pair = None
        previous = None
        for _, i, j, fraction in ticks:
            if previous != (i, j):
                rows = {k: value for k, value in rows.items() if k in (i, j)}
                for k in (i, j):
                    if k not in rows:
                        loaded = _read(self._sources[k], self._id_field, self._fields, self._hermite)
                        # Exact snapshots bypass ID matching. Retain the known
                        # family across them and across unlabelled mappings.
                        if loaded.family and family and loaded.family != family:
                            raise ValueError("Motion requires a common particle family.")
                        family = loaded.family or family
                        rows[k] = loaded
                pair = None if i == j else _match(rows[i], rows[j], self._fade)
                previous = (i, j)
            if pair is None:
                frame = {name: values.copy() for name, values in rows[i].fields.items()}
                frame.update(iord=rows[i].ids.copy(), pos=rows[i].pos.copy(), motion_weight=np.ones(len(rows[i].ids)))
            else:
                frame = _mix(rows[i], rows[j], pair, fraction, self._epochs[j] - self._epochs[i], self._box)
            if self._box is not None:
                frame["pos"] %= self._box
                frame["pos"][frame["pos"] == self._box] = 0
            for name, unit in (("pos", "kpc"), *self._fields.items()):
                if not np.isfinite(frame[name]).all():
                    raise ValueError(f"Interpolated {name} is outside the display range.")
                frame[name] = SimArray(frame[name], unit, copy=False)
            yield frame
