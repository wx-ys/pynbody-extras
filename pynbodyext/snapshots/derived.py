"""Gas-only quantities with native, class-scoped pynbody derivation and invalidation."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import family as families, units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.kernels.thermochemistry import (
    PROTON,
    hydrogen_nuclei,
    ideal_temperature,
    ionized_fraction,
    species_density,
    species_mass,
)
from pynbodyext.util._particle_fields import ParticleCopy, ParticleFamilyView, gas_scalar, mass_fraction

if TYPE_CHECKING:
    from collections.abc import Callable

_DEFAULT_BASIS = tuple(units.Unit(u) for u in ("kpc", "km s^-1", "Msol", "a", "h"))
_DEFAULT_LABELS = tuple(map(str, _DEFAULT_BASIS))


class GasFieldSnap(SimSnap):
    """Use with pynbody.new(class_=GasFieldSnap, ...) to enable local gas fields.

    Notes
    -----
    Fields are derived on the complete gas family, then sliced by pynbody.
    A stored array takes precedence. A mixed root cannot supply a gas-only
    quantity. Use a family view, including after index selection.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.snapshots import GasFieldSnap
    >>> sim = pynbody.new(gas=2, star=1, class_=GasFieldSnap)
    >>> sim["mass"].units = "Msol"
    >>> sim["mass"][:] = [4, 8, 1]
    >>> sim.gas["HIMassFraction"] = [0.25, 0.5]
    >>> sim.gas["mHI"].tolist()
    [1.0, 4.0]
    """

    # A path alone replays as pynbody.load without the gas definitions or
    # our reader's unit conventions. Only a named loader can reproduce them.
    _requires_explicit_loader = True

    @classmethod
    def _cached_unit_conversion(cls, from_unit: Any, dims: Any, ucut: int = 3) -> Any:
        # pynbody 2.8 hashes units by identity and rebuilds the default basis
        # on each physical_units() call. Reuse only identical units and labels.
        # The native cache holds target units. Each array still uses its own a/h.
        if tuple(dims) == _DEFAULT_BASIS and tuple(map(str, dims)) == _DEFAULT_LABELS:
            dims = _DEFAULT_BASIS
        return super()._cached_unit_conversion(from_unit, dims, ucut)

    def __getitem__(self, item: Any) -> Any:
        """Use the shared guarded view for families and native indexing elsewhere."""
        if isinstance(item, families.Family):
            return ParticleFamilyView(self, item)
        return super().__getitem__(item)

    def find_deriving_function(self, name: str) -> Any:
        """Resolve native recipes before local gas definitions on a collision."""
        fn = super().find_deriving_function(name)
        if getattr(fn, "_pynbodyext_particle_field", False):
            # Honor application or new upstream registrations on SimSnap,
            # including ones made after importing this module.
            return self._derived_array_registry.get(SimSnap, {}).get(name, fn)
        return fn

    def __delitem__(self, name: str) -> None:
        """Invalidate downstream caches even when forgetting an intermediate."""
        # The native mixed-snapshot lookup also calls del ancestor[name]
        # before trying a global recipe. A gas-only cache has no global
        # recipe. Only its owning family can remove it, even on a SubSnap.
        if self.has_family_key(name) and self.is_derived_array(name) and self._is_gas_recipe(name):
            raise KeyError(f"{name} requires a gas family view.")
        super().__delitem__(name)
        self._dirty(name)

    def _del_family_array(self, array_name: str, family: Any) -> None:
        super()._del_family_array(array_name, family)
        self._dirty(array_name)

    def _is_gas_recipe(self, name: str) -> bool:
        return getattr(self.find_deriving_function(name), "_pynbodyext_particle_field", False)

    def _create_family_array(self, array_name: str, family: Any, *args: Any, **kwargs: Any) -> None:
        # A later sibling assignment would otherwise promote a cached gas
        # result to a writable global column and sever its dependencies.
        if (
            family != families.gas
            and self.is_derived_array(array_name, families.gas)
            and self._is_gas_recipe(array_name)
        ):
            raise ValueError(f"Cannot store {array_name} for {family.name} alongside a derived gas field.")
        super()._create_family_array(array_name, family, *args, **kwargs)

    def _derive_array(self, name: str, fam: Any = None) -> None:
        # The copy-on-access loader also signals a miss via OSError. Do not
        # turn a stored gas density into a different SPH estimate on the root
        # or on a sibling that could promote its result over the original.
        fn = self.find_deriving_function(name)
        if (
            fn
            and not getattr(fn, "_pynbodyext_particle_field", False)
            and any(
                other != fam
                and (
                    name in self.loadable_keys(other)
                    or (name in self.family_keys(other) and not self.is_derived_array(name, other))
                )
                for other in self.families()
            )
        ):
            raise KeyError(f"{name} is stored for a different family.")
        super()._derive_array(name, fam)

    def get_copy_on_access_simsnap(self) -> SimSnap:
        """Keep the same definitions with a fresh dependency graph and cache."""
        return with_gas_fields(self)


class _GasCopy(ParticleCopy, GasFieldSnap):
    """A native particle fork with the gas definitions enabled."""


def with_gas_fields(sim: SimSnap) -> SimSnap:
    """Make an isolated copy-on-access snapshot with local gas fields.

    Parameters
    ----------
    sim : SimSnap
        Existing root or selection. Keep it unchanged while using the fork.

    Returns
    -------
    SimSnap
        A native lazy fork. Read and edit its own arrays to trigger invalidation.

    Notes
    -----
    The fork has a session identity. Only accessed input arrays are copied.
    Use GasFieldSnap with pynbody.new for direct in-memory construction.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.snapshots import with_gas_fields
    >>> source = pynbody.new(gas=1)
    >>> source["mass"].units = "Msol"
    >>> source["mass"][:] = 5
    >>> source["HIMassFraction"] = [0.25]
    >>> gas = with_gas_fields(source).gas
    >>> gas["mHI"].tolist()
    [1.25]
    """
    if not isinstance(sim, SimSnap):
        raise TypeError("Supply a pynbody snapshot or view.")
    return _GasCopy(sim)


def _gas_field(function: Callable[[SimSnap], SimArray]) -> Callable[[SimSnap], SimArray]:
    """Register only on our subclass. Native lookup always tries stored columns first."""

    @wraps(function)
    def derive(sim: SimSnap) -> SimArray:
        name = function.__name__
        if sim._unifamily != families.gas and sim.families() != [families.gas]:
            raise KeyError(f"{name} requires a gas family view.")
        root = sim.ancestor
        for other in root.families():
            if other != families.gas and (name in root.family_keys(other) or name in root.loadable_keys(other)):
                # Promotion of mixed stored and derived columns would sever dependencies.
                raise ValueError(f"Cannot derive {name} alongside a stored {other.name} field.")
        return function(sim)

    vars(derive)["_pynbodyext_particle_field"] = True
    return GasFieldSnap.derived_array(derive)


def _hydrogen(gas: SimSnap) -> np.ndarray:
    return mass_fraction(gas, ("GFM_Metals", 0), "Hydrogen", readonly=True)


def _density(gas: SimSnap) -> np.ndarray:
    return gas_scalar(gas, "rho", "g cm^-3", positive=True, readonly=True)


def _species_number(gas: SimSnap, name: str, fraction: np.ndarray) -> SimArray:
    return SimArray(species_density(name, _density(gas) / PROTON, fraction), "cm^-3")


def _atomic(gas: SimSnap) -> np.ndarray:
    return mass_fraction(gas, "HIMassFraction", "Atomic hydrogen", readonly=True)


def _molecular(gas: SimSnap) -> np.ndarray:
    return mass_fraction(gas, "H2IMassFraction", "Molecular hydrogen", readonly=True)


def _ionized(gas: SimSnap) -> tuple[np.ndarray, bool]:
    # The choice itself is a dependency. Adding an explicit column later
    # must invalidate the complementary estimate in pynbody's own cache.
    gas._dependency_tracker.touching("HIIMassFraction")
    # A copy of a family view may expose a stored global column only via
    # indexing. A loadable_keys membership test would choose the wrong basis.
    try:
        return mass_fraction(gas, "HIIMassFraction", "Ionized hydrogen", readonly=True), True
    except KeyError:
        neutral = mass_fraction(gas, "NeutralHydrogenAbundance", "Neutral hydrogen", readonly=True)
        return ionized_fraction(neutral), False


def _mass(gas: SimSnap, fraction: np.ndarray) -> SimArray:
    return SimArray(species_mass(gas_scalar(gas, "mass", "Msol", readonly=True), fraction), "Msol")


@_gas_field
def mH(gas: SimSnap) -> SimArray:
    """Total hydrogen mass from the first GFM element mass fraction."""
    return _mass(gas, _hydrogen(gas))


@_gas_field
def nH(gas: SimSnap) -> SimArray:
    """Hydrogen nuclei per cubic centimetre from stored density and hydrogen mass fraction."""
    return SimArray(hydrogen_nuclei(_density(gas), _hydrogen(gas)), "cm^-3")


@_gas_field
def mNeutral(gas: SimSnap) -> SimArray:
    """Total neutral reservoir, without choosing a molecular partition."""
    neutral = mass_fraction(gas, "NeutralHydrogenAbundance", "Neutral hydrogen", readonly=True)
    return SimArray(species_mass(gas_scalar(gas, "mH", "Msol", readonly=True), neutral), "Msol")


@_gas_field
def mHI(gas: SimSnap) -> SimArray:
    """Atomic H mass from an explicit HI mass fraction of gas."""
    return _mass(gas, _atomic(gas))


@_gas_field
def mHII(gas: SimSnap) -> SimArray:
    """Ionized H from a supplied gas mass fraction or the complement of total neutral H."""
    fraction, per_gas = _ionized(gas)
    if per_gas:
        return _mass(gas, fraction)
    return SimArray(species_mass(gas_scalar(gas, "mH", "Msol", readonly=True), fraction), "Msol")


@_gas_field
def mH2(gas: SimSnap) -> SimArray:
    """Mass of both nuclei of neutral H2 from its gas mass fraction."""
    return _mass(gas, _molecular(gas))


@_gas_field
def nHI(gas: SimSnap) -> SimArray:
    """Atomic hydrogen number density from its gas mass fraction."""
    return _species_number(gas, "nHI", _atomic(gas))


@_gas_field
def nHII(gas: SimSnap) -> SimArray:
    """Ionized hydrogen number density using the same reservoir as mHII."""
    fraction, per_gas = _ionized(gas)
    if per_gas:
        return _species_number(gas, "nHII", fraction)
    nuclei = gas_scalar(gas, "nH", "cm^-3", readonly=True)
    return SimArray(species_density("nHII", nuclei, fraction), "cm^-3")


@_gas_field
def nH2(gas: SimSnap) -> SimArray:
    """Molecular hydrogen number density counting one molecule per two nuclei."""
    return _species_number(gas, "nH2", _molecular(gas))


@_gas_field
def temp_ideal(gas: SimSnap) -> SimArray:
    """Monatomic energy-equivalent temperature, including effective EOS energies."""
    energy = gas_scalar(gas, "u", "erg g^-1", positive=True, readonly=True)
    electrons = gas_scalar(gas, "ElectronAbundance", "1", readonly=True)
    temperature = ideal_temperature(energy, _hydrogen(gas), electrons)
    if not np.isfinite(temperature).all() or np.any(temperature <= 0):
        raise ValueError("Ideal temperatures must be positive and finite.")
    return SimArray(temperature, "K")
