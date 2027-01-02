"""Checked cosmological AREPO input through pynbody's Gadget HDF5 file manager."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.snapshot.gadgethdf import ArepoHDFSnap, _GadgetHdfMultiFileManager
from pynbody.snapshot.namemapper import AdaptiveNameMapper

from pynbodyext.util._integers import as_integer

from ._arepo_schema import (
    _BUILTINS,
    FORMATION_FIELD,
    Column,
    Header,
    Signature,
    column,
    mapped_column,
    read_header,
    schema,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

_TYPES = {"gas": 0, "dm": 1, "lowres": 2, "tracer": 3, "star": 4, "bh": 5}


def _files(path: Path) -> tuple[Path, ...]:
    """Discover consecutive numbered shards of one snapshot."""
    if not path.is_dir() and not path.is_file():
        # Accept the same multi-file stem as pynbody.load.
        pattern = re.compile(re.escape(path.name) + r"\.0+\.(?:hdf5|h5)")
        first = [p for p in path.parent.iterdir() if pattern.fullmatch(p.name) and p.is_file()]
        if not first:
            raise FileNotFoundError(path)
        if len(first) != 1:
            raise ValueError("Choose one AREPO snapshot for this prefix.")
        path = first[0]
    if path.is_dir():
        files = [p for p in path.iterdir() if p.is_file() and p.suffix in (".hdf5", ".h5")]
        if not files:
            raise ValueError("No AREPO snapshot in this directory.")
        parts = _files(files[0])
        if len(parts) != len(files):
            raise ValueError("Choose one AREPO snapshot from this directory.")
        return parts
    root, dot, index = path.stem.rpartition(".")
    if not dot or not index.isdecimal():
        return (path,)
    pattern = re.compile(re.escape(root) + r"\.(\d+)" + re.escape(path.suffix))
    numbered = sorted((int(m[1]), p) for p in path.parent.iterdir() if (m := pattern.fullmatch(p.name)) and p.is_file())
    if [i for i, _ in numbered] != list(range(len(numbered))):
        raise ValueError("Expected consecutive AREPO snapshot parts starting at zero.")
    return tuple(p for _, p in numbered)


def particle_type(family: str | int) -> int:
    """Resolve a raw type without conflating distinct dark matter resolutions."""
    value = _TYPES.get(family, -1) if isinstance(family, str) else family
    result = as_integer(value, "family", minimum=0)
    if result >= 6:
        raise ValueError("Choose a valid AREPO family or an integer from 0 to 5.")
    return result


def selection_fields(sample: str | None, names: tuple[str, ...]) -> tuple[str, ...]:
    """Include the type-4 discriminator once for both checks and streaming."""
    if sample is not None and FORMATION_FIELD not in names:
        return (*names, FORMATION_FIELD)
    return names


class ArepoFiles(_GadgetHdfMultiFileManager):
    """Extend the native file set with whole-snapshot checks and bounded row access.

    The upstream constructor treats an explicit shard as a partial snapshot.
    For this API every spelling refers to the entire checked set, including
    zero-padded names and .h5 suffixes. Native HDF access, caching and bulk
    read fallbacks apply to both the snapshot and stream entry points.
    """

    def __init__(self, path: str | Path, *, streaming: bool = False):
        self.paths = _files(Path(path))
        first = self.paths[0]
        self.filename = first if len(self.paths) == 1 else first.with_suffix("").with_suffix("")
        self._bounded = streaming and len(self.paths) > 32
        self.counts: list[tuple[int, ...]] = []
        self.header: Header
        self.type3_tracers: bool | None = None
        self._alternate_names: dict[tuple[int, int, str], str] = {}
        try:
            super().__init__(self.filename)
            for i, file in self._shards():
                header, local = read_header(file, len(self.paths))
                if i == 0:
                    self.header = header
                elif header != self.header:
                    raise ValueError(f"Inconsistent AREPO headers in {self.paths[i]}.")
                self.counts.append(local)
                if local[3]:
                    group = file.get("PartType3", {})
                    material = "ParticleIDs" in group
                    tracers = "TracerID" in group
                    if material == tracers:
                        raise ValueError(
                            f"Cannot distinguish material particles from tracers in PartType3 of {self.paths[i]}."
                        )
                    if self.type3_tracers is not None and self.type3_tracers != tracers:
                        raise ValueError("Inconsistent PartType3 particle and tracer identities across shards.")
                    self.type3_tracers = tracers
            if tuple(map(sum, zip(*self.counts, strict=True))) != self.header.counts:
                raise ValueError("Aggregate particle counts disagree with NumPart_Total.")
        except BaseException:
            self.close()
            raise

    def _get_num_files(self, first_file: Any) -> int:
        # Bound upstream filename allocation by the observed shard count.
        return len(self.paths)

    def _make_filename_for_cpu(self, filename: str, n: int) -> str:
        return str(self.paths[n])

    def _shards(self) -> Iterator[tuple[int, Any]]:
        for i, file in enumerate(self):
            try:
                yield i, file
            finally:
                if self._bounded:
                    self._bulk_reader.close()
                    self._open_files.pop(i, None)
                    file.close()

    def close(self) -> None:
        """Release both direct-reader handles and the manager's HDF handles."""
        self._bulk_reader.close()
        for file in self._open_files.values():
            file.close()
        self._open_files.clear()

    @property
    def boxsize_kpc(self) -> float:
        """Return the physical side length using the same unit as streaming positions."""
        return self.header.box * column(self.header, "Coordinates", {}).scale(self.header)

    def constant_mass_msol(self, family: str | int) -> float | None:
        """Return the physical header mass for a material family when present."""
        ptype = particle_type(family)
        mass = self.header.masses[ptype]
        if (ptype == 3 and self.type3_tracers) or not mass:
            return None
        return mass * column(self.header, "Masses", {}).scale(self.header)

    def inspect(
        self, family: str | int, names: tuple[str, ...], extra: Mapping[str, Any], sample: str | None
    ) -> tuple[dict[str, Column], dict[str, Signature], dict[str, str]]:
        """Validate all requested and implicit selection columns before yielding rows."""
        ptype = particle_type(family)
        if sample is not None and (ptype != 4 or sample not in ("formed_stars", "wind")):
            raise ValueError("Choose sample='formed_stars' or 'wind' only for PartType4.")
        if family == "tracer" and self.type3_tracers is False:
            raise ValueError("Material PartType3 cannot be selected as a tracer.")
        if ptype == 3 and self.type3_tracers and set(names) - {"TracerID", "ParentID"}:
            raise ValueError("A tracer supports only TracerID and ParentID.")
        if set(extra) - set(names) or set(extra) & _BUILTINS:
            raise ValueError("Supply field_units only for additional requested columns.")
        # Match the native reader's format aliases. A request still exposes
        # its original spelling and an unknown extra stays an exact raw name.
        mapper = AdaptiveNameMapper(ArepoHDFSnap._namemapper_config_section, return_all_format_names=True)
        standard = {}
        specs = {}
        aliases = {}
        for key in selection_fields(sample, names):
            choices = tuple(mapper(mapper(key, reverse=True)))
            canonical, spec = mapped_column(self.header, choices)
            if spec is None or key not in choices:
                canonical, spec, choices = key, column(self.header, key, extra), (key,)
            elif key in extra and units.Unit(extra[key]) != spec.raw:
                raise ValueError(f"Inconsistent field_units for {key}.")
            if canonical in specs and key in names:
                raise ValueError(f"Duplicate AREPO alias for {canonical}.")
            standard[key] = canonical
            specs[canonical] = spec
            aliases[canonical] = choices
        return specs, self.check_columns(ptype, specs, aliases), standard

    def check_columns(
        self, ptype: int, specs: Mapping[str, Column | None], aliases: Mapping[str, tuple[str, ...]]
    ) -> dict[str, Signature]:
        """Require a single schema in every contributing shard, including header masses."""
        if not self.header.counts[ptype]:
            raise ValueError(f"Empty AREPO family {ptype} has no particle schema.")
        signatures: dict[str, Signature] = {}
        for i, file in self._shards():
            n = self.counts[i][ptype]
            group = file.get(f"PartType{ptype}")
            for name, spec in specs.items():
                ds = None
                if group is not None:
                    choices = aliases[name]
                    if len(choices) == 1:
                        ds = group.get(choices[0])
                    else:
                        found = [key for key in choices if key in group]
                        if len(found) > 1:
                            raise ValueError(f"Ambiguous AREPO fields for {name} in {self.paths[i]}.")
                        if found:
                            ds = group[found[0]]
                            if found[0] != name:
                                self._alternate_names[i, ptype, name] = found[0]
                if not n and ds is None:
                    continue
                field = f"PartType{ptype}/{name}"
                signature: Signature
                if name == "Masses" and self.header.masses[ptype]:
                    if ds is not None:
                        raise ValueError(f"Ambiguous MassTable and Masses in {self.paths[i]}.")
                    signature = Signature((), np.dtype(float))
                elif ds is None:
                    raise ValueError(f"Missing {field} in {self.paths[i]}.")
                else:
                    signature = schema(ds, name, n, spec)
                if signatures.setdefault(name, signature) != signature:
                    raise ValueError(f"Inconsistent shape or dtype or units for {field} in {self.paths[i]}.")
        return signatures

    def sources(self, family: str | int, standard: Mapping[str, str]) -> Iterator[tuple[int, dict[str, Any]]]:
        """Open each column once per contributing shard with pynbody's checked bulk reader."""
        ptype = particle_type(family)
        names = tuple(dict.fromkeys(standard.values()))
        for i, file in self._shards():
            n = self.counts[i][ptype]
            if n:
                group = file.get(f"PartType{ptype}")
                yield (
                    n,
                    {
                        name: self._bulk_reader.open(group[self._alternate_names.get((i, ptype, name), name)])
                        for name in names
                        if name != "Masses" or not self.header.masses[ptype]
                    },
                )
