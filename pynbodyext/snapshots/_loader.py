"""Native AREPO snapshot loading with checked cosmological units and field coverage."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pynbody
from pynbody import units
from pynbody.snapshot import SimSnap
from pynbody.snapshot.gadgethdf import ArepoHDFSnap

from ._arepo_schema import UNIT_ATTRIBUTES, Signature, column, mapped_column
from .arepo import ArepoFiles
from .derived import GasFieldSnap


class _CosmologicalArepoSnap(ArepoHDFSnap, GasFieldSnap):
    """Extend the native mapper, HDFArrayLoader, family layout and take selection."""

    @classmethod
    def _can_load(cls, f: Path, *, arepo_files: ArepoFiles | None = None) -> bool:
        # pynbody discovers subclasses even when they are absent from priority.
        # An ordinary pynbody.load must never select this opt-in convention.
        return arepo_files is not None and f == arepo_files.filename

    def __init__(self, filename: Path, *, arepo_files: ArepoFiles, take: Any):
        self._checked_columns: dict[tuple[int, str], tuple[Signature, Any]] = {}
        self._checked_files = arepo_files
        super().__init__(str(filename), take=take)

    def _init_hdf_filemanager(self, filename: str, **kwargs: Any) -> None:
        # Reuse the manager used for header validation, without reopening a shard.
        self._hdf_files = self._checked_files
        del self._checked_files

    def _init_unit_information(self) -> None:
        header = self._hdf_files.header
        self._file_units_system = [column(header, key, {}).raw for key in ("Velocities", "Coordinates", "Masses")]
        self._file_units_system.append(units.K)

    def _init_properties(self) -> None:
        header = self._hdf_files.header
        self.properties["a"] = header.a
        self.properties["h"] = header.h
        self.properties["boxsize"] = header.box * self._file_units_system[1]
        # Native initialization computes an age, even for a minimal cutout
        # without cosmological densities. Do not silently supply a cosmology.
        params = self._get_hdf_parameter_attrs()
        if "Time_GYR" in params or ("Omega0" in params and "OmegaLambda" in params):
            super()._init_properties()
            self.properties["a"] = header.a

    def _init_family_map(self) -> None:
        super()._init_family_map()
        counts = self._hdf_files.header.counts
        for fam, groups in list(self._family_to_group_map.items()):
            for group in groups.copy():
                if not counts[int(group.removeprefix("PartType"))]:
                    if any(
                        g[self._size_from_hdf5_key].size for g in self._hdf_files.iter_particle_groups_with_name(group)
                    ):
                        raise ValueError(f"Unexpected particles in empty {group}.")
                    groups.remove(group)
            if not groups:
                del self._family_to_group_map[fam]
        mapped = {group for groups in self._family_to_group_map.values() for group in groups}
        for i, count in enumerate(self._hdf_files.header.counts):
            if not count:
                continue
            if f"PartType{i}" in mapped:
                self._check_column(i, "iord")
            elif i != 3:
                raise ValueError(f"Missing ParticleIDs or family mapping for PartType{i}.")
        if not mapped:
            raise ValueError("No material particles. Use iter_arepo_particles for tracers.")

    def _get_take_parameter(self, **kwargs: Any) -> Any:
        take = super()._get_take_parameter(**kwargs)
        if take is None or isinstance(take, slice):
            return take
        indices = np.asarray(take)
        # LoadControl checks ordering but casts fractions and silently drops
        # out-of-domain rows. Bound indices in the native material layout.
        stop = sum(
            self._hdf_files.header.counts[int(group.removeprefix("PartType"))]
            for groups in self._family_to_group_map.values()
            for group in groups
        )
        if indices.ndim != 1 or (
            indices.size and (indices.dtype.kind not in "iu" or indices[0] < 0 or indices[-1] >= stop)
        ):
            raise ValueError("take requires a one-dimensional array of in-range integer indices.")
        return indices

    def loadable_keys(self, fam: Any = None) -> list[str]:
        if fam is not None:
            return self._loadable_family_keys.get(fam, [])
        # The upstream intersection includes families absent from a partial
        # load. A gas-only take can read rho directly from the root.
        selected = self.families()
        if self.partial_load and selected:
            return sorted(set.intersection(*(set(self.loadable_keys(f)) for f in selected)))
        return super().loadable_keys()

    def _get_units_from_hdf_attr(self, hdfattrs: Any) -> Any:
        # For fields without unit attributes the AREPO schema supplies the
        # unit after loading. Fully described extra fields use pynbody.
        if not all(k in hdfattrs for k in UNIT_ATTRIBUTES):
            return units.NoUnit()
        return super()._get_units_from_hdf_attr(hdfattrs)

    def _load_array(self, array_name: str, fam: Any = None) -> None:
        families = self.families() if fam is None else [fam]
        if array_name not in self.loadable_keys(fam):
            if fam is None and any(array_name in self.loadable_keys(f) for f in families):
                # OSError tells SimSnap to retry per family and potentially
                # derive a global array that obscures the on-disk gas field.
                raise KeyError(f"{array_name} is a family field. Select its family first.")
            raise OSError("No such array on disk")

        # A final family read also triggers pynbody's delayed promotion.
        # Check compatibility before it can cast integer IDs or merge units.
        if (
            fam is not None
            and len(self)
            and all(f == fam or array_name in self.family_keys(f) for f in self.families())
        ):
            families = self.families()
        if not families:
            # Empty take. The native loader needs one disk family to infer
            # shape and dtype even though it will request zero rows.
            families = self._families_ordered()
            fam = families[0]
        target = self if fam is None else self[fam]
        before = set(target.keys())
        try:
            raw_unit = None
            if array_name != self._eps_pynbody_name:
                raw_unit = self._check_mapped_field(array_name, families)
            super()._load_array(array_name, fam)
            if raw_unit is not None:
                target[array_name].units = raw_unit
        except BaseException as exc:
            # HDFArrayLoader fills an already installed destination. A real
            # backend failure must not be retried as a missing/derivable key.
            self._discard_failed_load(array_name, fam, set(target.keys()) - before)
            if not isinstance(exc, OSError):
                raise
            raise RuntimeError(f"Failed to load AREPO array {array_name!r}.") from exc

    def _promote_family_array(self, name: str, *args: Any, **kwargs: Any) -> Any:
        # For a zero-row take the native all-families test is vacuously
        # true, even before a family derivation has allocated its array.
        if not len(self) and not self.delay_promotion and name not in self.family_keys():
            return None
        return super()._promote_family_array(name, *args, **kwargs)

    def _discard_failed_load(self, name: str, fam: Any, created: set[str]) -> None:
        # In pynbody 2.8 delayed promotions run on exceptional exit too.
        # Cancel only the invalid destination, keeping siblings intact.
        pending = self._SimSnap__delayed_promotions
        pending[:] = [entry for entry in pending if entry[0] != name]
        for key in created:
            if key in self.keys():
                del self[key]
            elif fam is not None and key in self.family_keys(fam):
                self._del_family_array(key, fam)

    def _check_column(self, ptype: int, name: str) -> tuple[Signature, Any]:
        """Use the native mapper's aliases and cache only small schema facts."""
        key = (ptype, name)
        if key not in self._checked_columns:
            files = self._hdf_files
            aliases = tuple(self._translate_array_name(name))
            canonical, spec = mapped_column(files.header, aliases)
            signature = files.check_columns(ptype, {canonical: spec}, {canonical: aliases})[canonical]
            if signature.shape == (1,):
                raise ValueError(f"Native reads would flatten {canonical}. Use the bounded column reader.")
            if name == self._mass_pynbody_name:
                if np.dtype(self._mass_dtype).kind != "f":
                    raise ValueError("Native mass loading requires floating-point coordinates.")
                signature = signature._replace(dtype=self._mass_dtype)
            self._checked_columns[key] = signature, spec.raw if spec else None
        return self._checked_columns[key]

    def _check_mapped_field(self, name: str, families: list[Any]) -> Any:
        """Validate all shards before the native loader allocates a destination."""
        first = None
        for fam in families:
            for group in self._family_to_group_map[fam]:
                signature = self._check_column(int(group.removeprefix("PartType")), name)
                if first is None:
                    first = signature
                elif signature != first:
                    raise ValueError(f"Inconsistent AREPO schema for {name} across particle types.")
        return first[1] if first else None

    def write_array(self, *args: Any, **kwargs: Any) -> None:
        raise OSError("The checked cosmological AREPO adapter is read-only.")


def load_arepo(path: str | Path, *, take: slice | Sequence[int] | np.ndarray | None = None) -> SimSnap:
    """Open a checked cosmological AREPO snapshot with lazy pynbody fields.

    Parameters
    ----------
    path : str or Path
        One file, shard, numbered snapshot prefix or directory.
    take : slice or integer array, optional
        Strictly increasing material particle indices in pynbody order.

    Returns
    -------
    SimSnap
        A native ArepoHDFSnap with lazy raw arrays and a/h in their units.

    Notes
    -----
    Standard Gadget mappings apply. The default DM family includes low resolution
    particles. Type 4 includes winds. Tracers without ParticleIDs are available
    through iter_arepo_particles. Use physical_units() for persistent conversion.
    Supply a named logical loader for persistence to distinguish input conventions.

    Examples
    --------
    Use an AREPO snapshot where the first three material particles are gas.

    >>> from pynbodyext.snapshots import load_arepo
    >>> sim = load_arepo(snapshot, take=slice(0, 3))
    >>> sim.gas["pos"].in_units("kpc").shape
    (3, 3)
    """
    files = ArepoFiles(path)
    try:
        return pynbody.load(files.filename, priority=[_CosmologicalArepoSnap], arepo_files=files, take=take)
    except BaseException:
        files.close()
        raise
