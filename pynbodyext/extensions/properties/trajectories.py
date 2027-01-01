"""Particle tracks and observed crossings of a spherical aperture."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.util._particle_fields import particle_field, stored_field
from pynbodyext.util.arrays import integer_ids, match_ids

__all__ = ["ParticleSample"]


@PropertyBase.dataclass
class ParticleSample(PropertyBase[dict[str, Any]]):
    """Sample particles in query order in the current frame.

    Apply centering, wrapping and rest-frame corrections before measurement.
    Supply pos, the identifier, any extra fields and, by default, vel.
    To follow particles leaving an aperture, use the full gas family or a
    selection wide enough to cover their subsequent paths.

    Parameters
    ----------
    ids : sequence of integers
        Particle or tracer IDs in one stable namespace. Repeats are retained.
    id_field : str, default "iord"
        Field of unique integer IDs in the current selection.
    fields : mapping of str to str, optional
        Additional scalar fields mapped to physical units, for example
        {"mass": "Msol", "temp": "K"}.
    include_velocity : bool, default True
        Set False for position-only trajectories. Skip reading the velocity
        field and record its omission as None.

    Returns
    -------
    dict
        Both calc(sim) and calc.run(sim).value give ids, id_field, a present
        mask per query, position in kpc and velocity in km/s of shape (N, 3),
        plus extra fields of length N. Missing rows have NaN values.
        single_scales records the multiplier from the original float32
        unit to the requested unit for each single-precision scalar field.
        The velocity entry is None if omitted.

    See Also
    --------
    particle_trajectories : Join sampled frames by query.

    Notes
    -----
    Lookup matches IDs exactly. An absent ID in a restricted selection does not establish
    physical ejection. Matching IDs alone cannot establish gas ancestry.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    The first gas ID is 2**63 + 1.

    >>> from pynbodyext.properties import ParticleSample
    >>> sample = ParticleSample([2**63 + 1, 42])(gas)
    >>> assert sample["present"].tolist() == [True, False]
    """

    signature_name = "pynbodyext.properties.ParticleSample"
    signature_version = 1

    ids: ArrayLike
    id_field: str = Param.static(default="iord", kw_only=True)
    fields: Mapping[str, str] | None = Param.static(default=None, kw_only=True)
    include_velocity: bool = Param.static(default=True, kw_only=True)

    def __post_init__(self) -> None:
        # Freeze exact Python integers. A mixed signed/unsigned NumPy array
        # could round IDs, and a long array alone only gives a hash for replay.
        self.ids = tuple(map(int, integer_ids(self.ids, "ids")))
        record_init_value(self, "ids", self.ids)
        if not isinstance(self.id_field, str) or not self.id_field:
            raise ValueError("id_field must name an integer field.")
        if not isinstance(self.include_velocity, bool):
            raise ValueError("include_velocity must be a boolean.")
        if self.fields is not None:
            if not isinstance(self.fields, Mapping) or not all(
                isinstance(k, str) and k and k != self.id_field and isinstance(v, str) and v
                for k, v in self.fields.items()
            ):
                raise ValueError("fields must map additional scalar field names to physical units.")
            self.fields = dict(self.fields)
            record_init_value(self, "fields", self.fields)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Match particle IDs in query order and return positions, velocities, extra fields and a presence mask."""
        source, rows = match_ids(stored_field(sim, params.id_field), params.ids)
        present = np.zeros(len(params.ids), dtype=bool)
        present[rows] = True
        context = sim.conversion_context()
        single_scales: dict[str, float] = {}

        def sample(name: str, target: str, shape: tuple[int, ...] = ()) -> SimArray:
            field = particle_field(sim, name)
            raw = np.asarray(field)
            if raw.shape != (len(sim), *shape) or raw.dtype.kind not in "iuf":
                raise ValueError(f"Expected a real {'vector' if shape else 'scalar'} per particle in {name!r}.")
            selected = raw[source].astype(float, copy=False)
            factor = float(field.units.ratio(target, **context)) if target != "1" or units.has_unit(field) else 1.0
            if not shape and raw.dtype.kind == "f" and raw.dtype.itemsize == 4:
                single_scales[name] = factor
            selected *= factor
            if not np.isfinite(selected).all():
                raise ValueError(f"Sampled {name!r} must be finite.")
            values = np.full((len(present), *shape), np.nan)
            values[rows] = selected
            return SimArray(values, target)

        return {
            "ids": params.ids,
            "id_field": params.id_field,
            "present": present,
            "position": sample("pos", "kpc", (3,)),
            "velocity": sample("vel", "km s^-1", (3,)) if params.include_velocity else None,
            "fields": {key: sample(key, unit) for key, unit in (params.fields or {}).items()},
            "single_scales": single_scales,
        }
