"""Shared scalar, unit and weight checks for particle measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.snapshot.copy_on_access import CopyOnAccessSimSnap
from pynbody.snapshot.subsnap import FamilySubSnap

from pynbodyext.util.arrays import box_length, physical_unit, quantity_scale

if TYPE_CHECKING:
    from pynbody.array import SimArray
    from pynbody.snapshot import SimSnap


class ParticleFamilyView(FamilySubSnap):
    """Keep native family reads, but reject a global array hiding the requested field."""

    def __getitem__(self, item: Any) -> Any:
        # SimArray.sim applies the family at every level of a sliced array's
        # base chain. Keep the owning view so writes still reach _dirty below.
        if item is self._unifamily and item is not None:
            return self
        return super().__getitem__(item)

    def _get_array(self, name: str, index: Any = None, always_writable: bool = False) -> Any:
        # Check at read time, including reads delegated by a further slice.
        # A sibling calculation can populate a global array after selection.
        root = self.ancestor
        while True:
            if name in root.family_keys(self._unifamily) and name in root.keys():
                raise ValueError(
                    f"Global field {name!r} shadows the stored {self._unifamily.name} field. "
                    "Run the family measurement separately on a freshly loaded snapshot."
                )
            if not isinstance(root, CopyOnAccessSimSnap):
                break
            # A cache fork can copy the shadowing value without copying both
            # names. Check its source as well, without triggering field loads.
            root = root._copy_from.ancestor
        return super()._get_array(name, index, always_writable)

    def _dirty(self, name: str) -> None:
        # A single-family SimSnap stores derived arrays globally. In 2.8 a
        # family write otherwise tries to delete them from a subview.
        self.ancestor._dirty(name)


class ParticleCopy(CopyOnAccessSimSnap):
    """Copy only supplied columns, leaving recipes linked to this fork's inputs."""

    def __init__(self, base: SimSnap):
        # CopyOnAccessSimSnap appends to a string filename, even for Path inputs.
        super().__init__(base if isinstance(base.filename, str) else base[:])
        self._file_units_system = list(base._file_units_system)

    def derivable_keys(self) -> list[str]:
        """Include recipes inherited by the original reader."""
        return list(dict.fromkeys([*super().derivable_keys(), *self._copy_from.derivable_keys()]))

    def find_deriving_function(self, name: str) -> Any:
        # pynbody 2.8 checks just the underlying class's own registry. Use
        # its normal MRO lookup so inherited format-specific recipes win too.
        return self._copy_from.find_deriving_function(name) or super().find_deriving_function(name)

    def loadable_keys(self, fam: Any = None) -> list[str]:
        """Report only copyable columns. A warm family recipe is still derivable."""
        return [k for k in super().loadable_keys(fam) if not self._copy_from.is_derived_array(k, fam)]

    def _load_array(self, array_name: str, fam: Any = None) -> None:
        if self._copy_from.is_derived_array(array_name, fam):
            raise OSError("Recompute derived arrays in the fork.")
        super()._load_array(array_name, fam)

    def _get_preferred_dtype(self, array_name: str) -> Any:
        # CopyOnAccess assigns through __setitem__. During a lazy load,
        # keep the incoming dtype even if a narrower sibling was read first.
        if self.delay_promotion:
            return None
        return super()._get_preferred_dtype(array_name)

    def _promote_family_array(
        self, name: str, ndim: int = 1, dtype: Any = None, derived: bool = False, shared: Any = None
    ) -> Any:
        # At the end of the load pynbody has checked the dtype kinds, but
        # 2.8 would choose the first family's width, even for uint64 IDs.
        if not self.delay_promotion and dtype is None and self.has_family_key(name):
            parts = tuple(self._family_arrays[name].values())
            first = parts[0]
            for part in parts[1:]:
                # A selection can cover only families with the same key
                # but different meanings. Keep such columns family-local.
                if part.shape[1:] != first.shape[1:] or units.has_unit(part) != units.has_unit(first):
                    return None
                if units.has_unit(part) and part.units != first.units:
                    if first.dtype.kind in "iu":
                        return None  # A unit conversion could truncate an integer.
                    try:
                        part.units.ratio(first.units, **self.conversion_context())
                    except units.UnitsException:
                        return None
            dtype = np.result_type(*(part.dtype for part in parts))
        return super()._promote_family_array(name, ndim, dtype, derived, shared)


def check_field_names(*names: str) -> None:
    """Validate particle column names without selecting a particle population."""
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Field names must be nonempty strings.")


def particle_field(sim: SimSnap, name: str) -> Any:
    """Read supplied data or an explicitly enabled per-particle definition.

    Keep implicit SPH estimates and thermal models disabled where measurements
    require supplied data. A local definition must also work on a cold cache.
    """
    if getattr(sim.find_deriving_function(name), "_pynbodyext_particle_field", False):
        return sim[name]
    return stored_field(sim, name)


def stored_field(sim: SimSnap, name: str) -> Any:
    """Require a supplied column regardless of the state of pynbody's cache."""
    if sim.is_derived_array(name):
        # lazy_derive_off only blocks cold derivation. A previous access must
        # not turn a model estimate into supplied data.
        raise KeyError(f"Supply a stored particle field for {name!r}.")
    with sim.lazy_derive_off:
        return sim[name]


def mass_fraction(sim: SimSnap, source: Any, element: str, *, readonly: bool = False) -> np.ndarray:
    """Resolve a gas mass fraction from an element table, scalar field or validated constant."""
    if isinstance(source, tuple):
        field, i = source
        table = particle_field(sim, field)
        if table.ndim != 2 or table.shape[1] <= i:
            raise ValueError(f"Expected an element table with column {i} in {field}.")
        values = gas_scalar(sim, table[:, i], "1", role=field, readonly=readonly)
    elif isinstance(source, str):
        values = gas_scalar(sim, source, "1", readonly=readonly)
    else:
        values = np.full(len(sim), source, dtype=float)
    if np.any(values > 1):
        raise ValueError(f"{element} mass fraction exceeds unity.")
    return values


def _real_scalar(value: Any) -> bool:
    return np.isscalar(value) and np.asarray(value).dtype.kind in "iuf"


def _readonly_column(array: np.ndarray, scale: float, *, borrow_single: bool = False) -> np.ndarray:
    """Borrow singles only for readers that promote before arithmetic."""
    if scale != 1:
        values = np.multiply(array, scale, dtype=float)
    elif borrow_single and array.dtype == np.float32 and array.flags.aligned:
        values = array.view()
    else:
        values = np.asarray(array, dtype=float).view()
    values.flags.writeable = False
    return values


def _physical(sim: SimSnap, field: str, unit: str, *, readonly: bool = False) -> np.ndarray:
    """Convert in double precision while the cosmological context is available."""
    array = sim[field]
    scale = array.units.ratio(unit, **sim.conversion_context())
    values = _readonly_column(np.asarray(array), scale) if readonly else np.asarray(array, dtype=float) * scale
    if not np.isfinite(values).all():
        raise ValueError(f"Particle field {field!r} must be finite.")
    return values


def gas_scalar(
    sim: SimSnap,
    field: str | SimArray,
    target: Any,
    *,
    positive: bool = False,
    signed: bool = False,
    role: str | None = None,
    readonly: bool = False,
    borrow_single: bool = False,
) -> np.ndarray:
    """Read a scalar field in the target units, or use None for its native values."""
    name = role or (field if isinstance(field, str) else "Gas input")
    array = particle_field(sim, field) if isinstance(field, str) else field
    raw = np.asarray(array)
    if raw.shape != (len(sim),) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain one real value per particle.")
    native = target is None or (target == "1" and not units.has_unit(array))
    scale = 1.0 if native else quantity_scale(array, target, **sim.conversion_context())
    if readonly:
        values = _readonly_column(raw, scale, borrow_single=borrow_single)
    else:
        values = np.asarray(raw, dtype=float)
        if not native:
            values = values * scale
    if not np.isfinite(values).all():
        raise ValueError(f"{name} values must be finite.")
    if positive and np.any(values <= 0):
        raise ValueError(f"{name} values must be positive.")
    if not signed and np.any(values < 0):
        raise ValueError(f"{name} values must be nonnegative.")
    return values


def scalar_weights(
    sim: SimSnap, field: str, *, mass: np.ndarray | None = None, readonly: bool = False, borrow_single: bool = False
) -> tuple[np.ndarray, Any]:
    """Resolve a and h for nonnegative weights. Read-only consumers can borrow compatible fields."""
    if field == "mass":
        if mass is None:
            mass = gas_scalar(sim, field, "Msol", readonly=readonly, borrow_single=borrow_single)
        return mass, units.Unit("Msol")
    array = particle_field(sim, field)
    unit = physical_unit(array.units) if units.has_unit(array) else "1"
    return gas_scalar(sim, array, unit, role=field, readonly=readonly, borrow_single=borrow_single), unit


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def gas_volume(sim: SimSnap) -> np.ndarray:
    """Physical volumes m/rho in cm³, retaining the active particle order."""
    if len(sim.gas) != len(sim):
        raise ValueError("Select gas particles before measuring gas volumes.")
    mass = gas_scalar(sim, "mass", "g")
    density = gas_scalar(sim, "rho", "g cm^-3", positive=True)
    return mass / density


def _read(
    sim: SimSnap,
    name: str,
    target: str | None,
    *,
    allow_missing: bool = False,
    readonly: bool = False,
    borrow_single: bool = False,
    column: Any = None,
) -> tuple[np.ndarray, Any]:
    array = particle_field(sim, name) if column is None else column
    raw = np.asarray(array)
    if raw.shape[:1] != (len(sim),) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have one real scalar or array per particle.")
    source = array.units if units.has_unit(array) else units.Unit("1")
    if target is None:
        target = {"mass": "Msol", "rho": "Msol kpc^-3", "vel": "km s^-1", "pos": "kpc"}.get(name)
    unit = physical_unit(source) if target is None else units.Unit(target)
    scale = source.ratio(unit, **sim.conversion_context())
    if readonly:
        values = _readonly_column(raw, scale, borrow_single=borrow_single)
    else:
        values = np.asarray(raw, dtype=float) * scale
    if not allow_missing and not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite.")
    return values, unit


def coordinates(sim: SimSnap, box_size: Any) -> tuple[np.ndarray, float]:
    """Native coordinates for distance comparisons and a conversion to physical kpc."""
    pos = sim["pos"]
    scale = pos.units.ratio("kpc", **sim.conversion_context())
    xyz = np.asarray(pos, dtype=float)
    if xyz.shape != (len(sim), 3) or not np.isfinite(xyz).all():
        raise ValueError("Positions must be finite three-vectors.")
    if box_size is not None:
        length = box_length(box_size)
        xyz = xyz % length
        # A tiny negative coordinate can round all the way up to the box edge.
        xyz[xyz == length] = 0
    return xyz, scale


def profile_radii(sim: SimSnap, *, projected: bool) -> np.ndarray:
    """Use the bin coordinate, promoting before conversion to physical kpc."""
    if not len(sim):
        return np.empty(0)
    field = "rxy" if projected else "r"
    return gas_scalar(sim, sim[field], "kpc", role=field, readonly=True)


def shell_radii(sim: SimSnap, *, norm: np.ndarray | None = None) -> np.ndarray:
    """Use r in position units, reusing a projection's double norm for validation if available."""
    if not len(sim):
        return np.empty(0)
    pos = sim["pos"]
    radial = sim["r"]
    # Dividing identical composite units can yield the predecessor of 1.
    # A native coordinate exactly on a shell edge must not be rescaled.
    target = None if units.has_unit(radial) and radial.units == pos.units else pos.units
    radius = gas_scalar(sim, radial, target, role="Radial positions", readonly=True)
    # Recomputing a float32 norm in float64 can move a boundary particle
    # into a different shell. Use the norm only to reject unrelated r fields.
    precision = float(np.finfo(float).eps)
    for array in (pos, radial):
        if array.dtype.kind == "f":
            precision = max(precision, float(np.finfo(array.dtype).eps))
    if norm is None:
        xyz = np.asarray(pos)
        norm = np.sqrt(np.einsum("ij,ij->i", xyz, xyz, dtype=float))
    if not np.allclose(radius, norm, rtol=4 * precision, atol=0):
        raise ValueError("Spherical shells require r to match the distance computed from particle positions.")
    return radius


def particle_column(sim: SimSnap, name: str) -> Any:
    """Convert physical units, keeping dimensionless integer targets and companions exact."""
    from pynbody.array import SimArray

    column = particle_field(sim, name)
    if column.dtype.kind in "iu" and (not units.has_unit(column) or column.units == units.Unit("1")):
        return column
    values, unit = _read(sim, name, None, allow_missing=True, column=column)
    return SimArray(values, unit)
