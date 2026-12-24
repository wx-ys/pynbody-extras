"""Prepare reusable SPH smoothing lengths and validate their numerical inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pynbody
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot.subsnap import FamilySubSnap

from ._sph.geometry import _length, _snapshot_smoothing, smooth_array

__all__ = ["PreparedSPH", "prepare_sph"]


def _unit_key(unit: Any) -> tuple[str, float | None]:
    # CompositeUnit.__str__ rounds scale factors to three significant figures.
    scale = None if unit is None or isinstance(unit, units.NoUnit) else float(unit.irrep())
    return str(unit), scale


def _whole_sample(sim: Any) -> bool:
    return sim is sim.ancestor or (isinstance(sim, FamilySubSnap) and sim.base is sim.ancestor)


def _identity(sim: Any, source: str) -> str:
    """Fingerprint the exact population, its ordering and the neighbourhood definition."""
    config = pynbody.config
    tree = getattr(sim, "kdtree", None)
    box = sim.properties.get("boxsize")
    if tree is not None:
        # pynbody reuses an existing tree after a boxsize property edit.
        period = float(box.in_units(sim["pos"].units)) if box and units.is_unit_like(box) else box
        if tree.boxsize != (period or None):
            raise ValueError("The existing KDTree has a different boxsize. Rebuild it before preparing SPH.")
    if box is not None:
        box = _unit_key(box) if units.is_unit(box) else (float(box), _unit_key(getattr(box, "units", None)))
    population = tuple((fam.name, len(sim[fam])) for fam in sim.families())
    meta = (
        "sph-lengths-v1",
        pynbody.__version__,
        np.__version__,
        config["number_of_threads"],
        config["sph"]["smooth-particles"],
        config["sph"]["tree-leafsize"],
        getattr(tree, "num_threads", config["number_of_threads"]),
        getattr(tree, "leafsize", config["sph"]["tree-leafsize"]),
        source,
        type(sim.ancestor).__qualname__,
        sim.filename,
        population,
        box,
        sorted(sim.conversion_context().items()),
    )
    digest = sha256(repr(meta).encode())

    def add(values: Any) -> None:
        array = np.asarray(values)
        if array.dtype.kind not in "fiu" or np.ma.is_masked(values):
            raise ValueError("SPH preparation requires numeric unmasked particle data.")
        digest.update(repr((array.dtype.str, array.shape, _unit_key(getattr(values, "units", None)))).encode())
        digest.update(np.ascontiguousarray(array).data)

    if not _whole_sample(sim):
        add(sim.get_index_list(sim.ancestor))
    add(sim["pos"])
    add(sim["mass"])
    if "iord" in sim.keys() or "iord" in sim.loadable_keys():
        add(sim["iord"])
    return digest.hexdigest()


def _supplied(sim: Any, source: str) -> bool:
    # A slice may get its smooth field from neighbours outside the slice.
    # Read that field before reuse, even when the selected positions match.
    return source == "snapshot" and (
        not _whole_sample(sim)
        or "smooth" in sim.keys()
        or "smooth" in sim.loadable_keys()
        or "smooth" in sim.family_keys()
    )


def _checksum(key: str, supplied: bool, dtype: np.dtype, unit: Any, data: bytes | memoryview) -> bytes:
    digest = sha256(repr((key, supplied, dtype.str, _unit_key(unit))).encode())
    digest.update(data)
    return digest.digest()


def _read(path: Path, key: str, sim: Any, supplied: bool, template: Any) -> np.ndarray | None:
    """Read one bounded, checksummed record of native smoothing values."""
    dtype = template.dtype
    size = len(sim) * dtype.itemsize
    try:
        with path.open("rb") as stream:
            tag = stream.read(1)
            if tag not in (b"S", b"D") or (tag == b"S" and not supplied):
                return None
            checksum = stream.read(32)
            data = stream.read(size + 1)
    except FileNotFoundError:
        return None
    if len(data) != size or checksum != _checksum(key, tag == b"S", dtype, template.units, data):
        return None
    lengths = np.frombuffer(data, dtype=dtype)
    if supplied and not np.array_equal(lengths, template):
        return None
    return lengths


def _write(path: Path, key: str, supplied: bool, unit: Any, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = values.data
    checksum = _checksum(key, supplied, values.dtype, unit, data)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write((b"S" if supplied else b"D") + checksum)
            stream.write(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True, eq=False)
class PreparedSPH:
    """Detached smoothing lengths for one ordered particle population.

    Create with :func:`prepare_sph`. The grid validates these inputs when
    building its render plan. Rebuild views after changing a snapshot.

    Attributes
    ----------
    smooth : str
        Source of the smoothing lengths, either snapshot or kdtree.
    cache_hit : bool
        True when preparation reused a verified disk entry. Repeated use
        of this in-memory object leaves the flag unchanged.

    See Also
    --------
    prepare_sph : Prepare lengths for one selection with optional disk reuse.
    Bin1D : Build a projection grid for that same particle sample.

    Notes
    -----
    Pass this object as prepared to a live grid's sph_render view. Detector
    dimensions may change between projections, but particle order, source
    and neighbourhood definition must match. The resolve method validates
    the sample and returns a read-only vector in the requested length unit.
    With target=None the vector uses the position unit.

    Examples
    --------
    >>> import numpy as np
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import prepare_sph
    >>> gas = pynbody.new(gas=2)
    >>> gas["pos"].units = "kpc"
    >>> gas["mass"] = SimArray([1., 2.], "Msol")
    >>> gas["smooth"] = SimArray([100., 200.], "pc")
    >>> lengths = prepare_sph(gas)
    >>> h = lengths.resolve(gas, source="snapshot", target=None)
    >>> assert np.allclose(h, [0.1, 0.2]) and not h.flags.writeable
    """

    smooth: str
    cache_hit: bool
    _key: str = field(repr=False)
    _supplied: bool = field(repr=False)
    _values: np.ndarray = field(repr=False)
    _unit: Any = field(repr=False)

    def resolve(self, sim: Any, *, source: str, target: Any) -> np.ndarray:
        """Verify the requested source and inputs, then convert to the grid's length unit."""
        if source != self.smooth or self._key != _identity(sim, source):
            raise ValueError("Prepared SPH inputs do not match the smoothing source or particle sample.")
        if _supplied(sim, source):
            current = _snapshot_smoothing(sim)
            if (
                np.ma.is_masked(current)
                or current.dtype != self._values.dtype
                or _unit_key(current.units) != _unit_key(self._unit)
                or not np.array_equal(current, self._values)
            ):
                raise ValueError("Prepared SPH inputs do not match the snapshot smoothing lengths.")
        elif self._supplied:
            raise ValueError("Prepared SPH inputs require matching snapshot smoothing lengths.")
        values = SimArray(self._values, self._unit)
        if target is None:
            target = sim["pos"].units
        result = np.asarray(_length(values, sim, target), dtype=float)
        result.setflags(write=False)
        return result


def prepare_sph(sim: Any, *, smooth: str = "snapshot", cache: str | Path | None = None) -> PreparedSPH:
    """Prepare smoothing lengths for repeated rendering of one particle sample.

    Use the snapshot's own lengths by default or pass ``smooth="kdtree"``
    for pynbody's estimate over this selection. A path opts into an atomic
    local disk cache. Both None and "memory" keep only the returned object.
    An invalid record is recomputed. The cache never sets a snapshot field.

    Parameters
    ----------
    sim : SimSnap
        Snapshot or particle selection with numeric, unmasked pos and mass.
        Use the same ordered sample that will be passed to the projection.
    smooth : {'snapshot', 'kdtree'}, optional
        Use the snapshot's smooth field by default, including supplied
        values. The kdtree option estimates lengths over the current sample
        even when a snapshot field exists.
    cache : str, Path or None, optional
        Directory for local smoothing files. None and "memory" disable disk IO.

    Returns
    -------
    PreparedSPH
        One detached length per particle with the source and disk reuse status.
        Pass it to grid.sph_render(prepared=lengths) on a live result.

    Raises
    ------
    ValueError
        The source is unknown, lengths are missing, nonfinite or nonpositive,
        or an existing tree has an inconsistent periodic box.

    See Also
    --------
    PreparedSPH : Resolve the validated lengths in a grid's units.

    Notes
    -----
    Snapshot smoothing on a slice can depend on neighbours outside the
    slice. For that reason the parent field is checked even on a cache hit.
    Reuse checks include positions, masses, available particle IDs, units,
    family and row order, periodicity, conversion context and solver settings.
    Disk entries contain lengths and validation metadata only. After particle
    edits, refresh stale smoothing fields before preparing the sample again.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import prepare_sph
    >>> gas = pynbody.new(gas=2)
    >>> gas["pos"].units = "kpc"
    >>> gas["mass"] = SimArray([1., 2.], "Msol")
    >>> gas["smooth"] = SimArray([0.1, 0.2], "kpc")
    >>> with TemporaryDirectory() as folder:
    ...     first = prepare_sph(gas, cache=folder)
    ...     again = prepare_sph(gas, cache=folder)
    >>> assert not first.cache_hit and again.cache_hit
    """
    if smooth not in ("snapshot", "kdtree"):
        raise ValueError("Choose smooth='snapshot' or smooth='kdtree'.")
    key = _identity(sim, smooth)
    path = None if cache is None or cache == "memory" else Path(cache) / f"{key}.sph"
    supplied = _supplied(sim, smooth)
    template = _snapshot_smoothing(sim) if supplied else sim["pos"]
    values = _read(path, key, sim, supplied, template) if path is not None else None
    hit = values is not None
    if values is None:
        if smooth == "snapshot":
            if not supplied:
                template = _snapshot_smoothing(sim)
            raw = np.asarray(template)
        else:
            raw = smooth_array(sim, source=smooth).astype(template.dtype, copy=False)
        if np.ma.is_masked(template) or raw.shape != (len(sim),) or not np.isfinite(raw).all() or np.any(raw <= 0):
            raise ValueError("SPH requires one finite positive smoothing length per particle.")
        # Own immutable bytes while retaining the source precision for unit conversion.
        values = np.frombuffer(raw.tobytes(), dtype=raw.dtype)
        if path is not None:
            _write(path, key, supplied, template.units, values)
    return PreparedSPH(smooth, hit, key, supplied, values, template.units)
