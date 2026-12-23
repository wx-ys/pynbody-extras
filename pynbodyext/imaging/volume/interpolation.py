"""Bind detached physical fields to reusable mesh geometry and sparse interpolation weights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from functools import cached_property
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import increasing_edges, lengths_in_kpc
from pynbodyext.util.voronoi import scalar_column

from . import _sibson
from ._interpolation_weights import sample, sample_many
from ._mesh_grid import MeshGrid, _positive
from .cells import _domain
from .voronoi import VoronoiVolume

_Weights = tuple[np.ndarray, np.ndarray, np.ndarray]
_Edges = tuple[np.ndarray, ...]
_Fields = tuple[tuple[str, str], ...]
_RESERVED = ("axes", "edges", "include_rightmost", "periodic")


def grid_spec(resolution: Any, edges: Any) -> tuple[tuple[int, ...] | None, tuple[tuple[float, ...], ...] | None]:
    """Freeze one xyz grid definition in kpc for calculator replay."""
    if (resolution is None) == (edges is None):
        raise ValueError("Supply either resolution or three edge vectors.")
    if edges is None:
        if np.ma.is_masked(resolution):
            raise ValueError("Use an unmasked resolution.")
        sizes = (resolution,) * 3 if np.ndim(resolution) == 0 else tuple(resolution)
        if len(sizes) != 3:
            raise ValueError("Use a scalar or three integer resolutions.")
        return tuple(map(_positive, sizes)), None
    arrays = tuple(increasing_edges(lengths_in_kpc(axis), "edges") for axis in edges)
    if len(arrays) != 3 or any(len(a) < 2 for a in arrays):
        raise ValueError("Supply three physical edge vectors with at least two entries each.")
    return None, tuple(tuple(a.tolist()) for a in arrays)


def _masses(column: SimArray) -> np.ndarray:
    """Bare numerical masses denote solar masses."""
    try:
        scale = 1.0 if column.units == units.Unit("1") else column.units.ratio("Msol")
    except units.UnitsException as exc:
        raise ValueError("The mass column must have mass units.") from exc
    raw = np.asarray(column, dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        values = raw * scale
    if (
        np.any(raw < 0)
        or np.any((raw > 0) & (values <= 0))
        or not np.isfinite(values).all()
        or not np.isfinite(values.sum())
    ):
        raise ValueError("Supply finite nonnegative site masses with a finite total mass.")
    return values


def field_spec(fields: Any, masses: Any) -> tuple[_Fields, _Fields]:
    """Freeze names or output-to-input mappings, including pairs from a saved Post."""
    outputs: set[str] = set()

    def normalize(selection: Any) -> _Fields:
        if selection is None:
            return ()
        if isinstance(selection, Mapping):
            selection = tuple(selection.items())
        elif isinstance(selection, str):
            selection = (selection,)
        elif not isinstance(selection, Sequence):
            raise TypeError("Use a sequence of field names or a mapping of output to source names.")
        result = []
        for item in selection:
            if isinstance(item, str):
                name = key = item
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                name, key = item
            else:
                raise ValueError("Use named fields or pairs of output and source names.")
            if not all(isinstance(s, str) and s.isidentifier() for s in (name, key)):
                raise ValueError("Use field identifiers.")
            if name in outputs or name in _RESERVED:
                raise ValueError("Supply distinct output names separate from the grid geometry.")
            outputs.add(name)
            result.append((name, key))
        return tuple(result)

    columns, densities = normalize(fields), normalize(masses)
    if not outputs:
        raise ValueError("Select at least one field or mass column.")
    return columns, densities


class MeshIndex:
    """Prepare one measured geometry for independent scalar and joint field bindings.

    Parameters
    ----------
    volume : VoronoiVolume
        Measured Voronoi geometry and columns in generator order.
    method : str
        Choose 'dtfe' or 'natural_neighbor' for the lifetime of this index.
    bounds : array_like, optional
        Optional lower and upper xyz corners in kpc for finite natural
        neighbours. Omit with DTFE or prepared geometry.
    workers : int, default 1
        Positive construction worker count. Only periodic DTFE permits more than
        one.

    Returns
    -------
    MeshIndex
        Reusable geometry with site volumes in kpc³.

    See Also
    --------
    MeshInterpolator : Bind one column to prepared geometry.

    Notes
    -----
    The DTFE tree belongs to the Voronoi volume. Each binding snapshots only its
    selected columns. With unchanged sites, with_fields accepts new arrays in
    generator order. For changed positions or periods prepare a new volume.

    DTFE uses one quarter of the incident tetrahedral volumes per vertex. Natural
    neighbour interpolation uses Voronoi volumes. Extra workers are available only
    for periodic DTFE geometry.

    Examples
    --------
    Use mesh, a measured periodic Voronoi volume occupying an 8 kpc³ cube.

    >>> from pynbodyext.imaging.volume import MeshIndex
    >>> import numpy as np
    >>> index = MeshIndex(mesh, method="dtfe")
    >>> assert np.isclose(index.site_volumes.sum(), 8)
    """

    def __init__(self, volume: VoronoiVolume, *, method: str, bounds: Any = None, workers: int = 1) -> None:
        if not isinstance(volume, VoronoiVolume):
            raise TypeError("Supply a measured Voronoi volume.")
        if method not in ("natural_neighbor", "dtfe"):
            raise ValueError("Choose natural_neighbor or dtfe.")
        if isinstance(workers, (bool, np.timedelta64)) or not isinstance(workers, (int, np.integer)) or workers < 1:
            raise ValueError("Use a positive integer number of workers.")
        if workers != 1 and (method != "dtfe" or volume._index.side is None):
            raise ValueError("Multiple construction workers require a periodic DTFE mesh.")
        self._volume = volume
        self._index = volume._index
        self.method = method
        self._bounds = None
        self._tetra = None
        if method == "dtfe":
            if bounds is not None:
                raise ValueError("DTFE uses the convex hull or periodic box. Omit bounds.")
            self._tetra = volume._delaunay(int(workers))
        else:
            self._bounds = _domain(self._index, volume._bounds if bounds is None else bounds)
            if volume._bounds is not None and (
                self._bounds is None or not np.array_equal(self._bounds, volume._bounds)
            ):
                raise ValueError("Natural neighbor bounds must match the measured domain.")

    def with_fields(self, **columns: Any) -> MeshIndex:
        """Return a new binding context for arrays in the same physical site order."""
        if not columns or any(not k.isidentifier() or k in ("sites", "boxsize") for k in columns):
            raise ValueError("Supply named scalar columns in the original site order.")
        result = copy(self)
        volume = result._volume = copy(self._volume)
        volume._fields = volume._fields.copy()
        volume._gradients = {}
        for name, data in columns.items():
            volume._fields[name] = scalar_column(data, len(self._index.sites))
        return result

    def interpolate(
        self, *, field: str | None = None, mass: str | None = None, fields: Any = None, masses: Any = None
    ) -> MeshInterpolator | MeshFields:
        """Bind a single sampler or several channels on this geometry."""
        if fields is not None or masses is not None:
            if field is not None or mass is not None:
                raise ValueError("Choose field/mass or fields/masses, without mixing the two forms.")
            return MeshFields(self, fields=fields, masses=masses)
        return MeshInterpolator(self, field=field, mass=mass)

    @cached_property
    def site_volumes(self) -> SimArray:
        """Return Voronoi cell volumes or one quarter of each incident tetrahedron sum."""
        if self._tetra is None:
            return self._volume.cell_geometry(bounds=self._bounds).volumes
        data = SimArray(self._tetra.volumes, "kpc^3", copy=True)
        data.flags.writeable = False
        return data

    def weights(self, points: Any) -> _Weights:
        """Return batch-local CSR rows for (n, 3) positions.

        Bare lengths use kpc.
        """
        xyz = lengths_in_kpc(points)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Supply xyz positions with shape (n, 3).")
        if self._tetra is not None:
            return self._tetra.weights(xyz)
        return _sibson.weights(self._index, xyz, self._bounds)

    def _extent(self) -> np.ndarray:
        if self._index.side is not None:
            return np.array([np.zeros(3), self._index.side])
        if self._bounds is not None:
            return self._bounds
        sites = self._index.sites
        return np.array([sites.min(axis=0), sites.max(axis=0)])

    def _check_extent(self, edges: _Edges, conservative: bool) -> bool:
        low, high = np.array([(e[0], e[-1]) for e in edges]).T
        if self._index.side is not None:
            # Include the uncertainty in subtracting a translated origin.
            # Reject grids whose absolute coordinates cannot resolve a period.
            side = self._index.side
            rounding = np.spacing(np.abs(low)) + np.spacing(np.abs(high))
            tolerance = np.minimum(8 * np.finfo(float).eps * side + rounding, 1e-12 * side)
            full = np.all(np.abs((high - low) - side) <= tolerance)
            if conservative and not full:
                raise ValueError("Conservation requires exactly one complete periodic box.")
            return bool(full)
        lower, upper = self._extent()
        if conservative and (np.any(low > lower) or np.any(high < upper)):
            raise ValueError("Conservation requires the complete mesh domain.")
        if self._bounds is not None and (np.any(low < lower) or np.any(high > upper)):
            raise ValueError("The grid extends outside finite natural neighbor bounds.")
        return False


def _geometry(volume: VoronoiVolume | MeshIndex, method: str | None, bounds: Any) -> MeshIndex:
    if isinstance(volume, MeshIndex):
        if method is not None or bounds is not None:
            raise ValueError("The prepared mesh already specifies its method and bounds.")
        return volume
    if method is None:
        raise ValueError("Choose natural_neighbor or dtfe.")
    return MeshIndex(volume, method=method, bounds=bounds)


class MeshInterpolator:
    """Sample one scalar column or the density of an explicit site mass column.

    Parameters
    ----------
    volume : VoronoiVolume | MeshIndex
        Measured Voronoi volume or prepared MeshIndex.
    method : str | None, optional
        Choose 'natural_neighbor' or 'dtfe'. Omit with prepared geometry.
    field : str | None, optional
        Scalar name, default rho if no mass is selected.
    mass : str | None, optional
        Mass column to convert to density in Msol/kpc³ instead of a scalar.
    bounds : array_like, optional
        Optional lower and upper xyz corners in kpc for finite natural
        neighbours. Omit with DTFE or prepared geometry.

    Returns
    -------
    MeshInterpolator
        Sampler retaining field units or returning mass density in Msol/kpc³.

    See Also
    --------
    MeshFields : Sample multiple fields sharing each stencil.

    Notes
    -----
    DTFE weights sites by tetrahedral barycentric coordinates. Natural neighbours
    use overlapping Voronoi volumes. Mass columns first divide each mass by its
    site volume. These are point samples, so a coarse grid of them need not
    conserve total mass.

    Examples
    --------
    Use a periodic Voronoi volume mesh with a constant 40 K field.

    >>> from pynbodyext.imaging.volume import MeshInterpolator
    >>> import numpy as np
    >>> m = MeshInterpolator(mesh, method="dtfe", field="temp")
    >>> assert np.isclose(m.sample([1.0, 1.0, 1.0]), 40)
    """

    def __init__(
        self,
        volume: VoronoiVolume | MeshIndex,
        *,
        method: str | None = None,
        field: str | None = None,
        mass: str | None = None,
        bounds: Any = None,
    ) -> None:
        if field is not None and mass is not None:
            raise ValueError("Select either a scalar field or a mass column.")
        key = mass if mass is not None else ("rho" if field is None else field)
        if not isinstance(key, str) or not key:
            raise ValueError("Use a nonempty scalar or mass column name.")
        self.geometry = _geometry(volume, method, bounds)
        self._volume = self.geometry._volume
        self.method = self.geometry.method
        self.field = key
        column = self._volume[key]
        self._mass = None if mass is None else _masses(column)
        if self._mass is None:
            self.site_values = column.copy()
        else:
            with np.errstate(over="ignore", under="ignore"):
                density = self._mass / np.asarray(self.site_volumes)
            if not np.isfinite(density).all() or np.any((self._mass > 0) & (density == 0)):
                raise ValueError("Unresolved mass density. Rescale the source.")
            self.site_values = SimArray(density, "Msol kpc^-3", copy=False)
        self.site_values.flags.writeable = False

    @property
    def site_volumes(self) -> SimArray:
        """The physical support volume of each source basis."""
        return self.geometry.site_volumes

    def sample(self, points: Any, *, batch_size: int = 4096) -> SimArray:
        """Sample (..., 3) positions.

        Return NaN outside a finite DTFE hull.
        """
        return self.as_fields().sample(points, batch_size=batch_size)["values"]

    def as_fields(self, name: str = "values") -> MeshFields:
        """Expose this exact column snapshot as a named grid channel."""
        if not isinstance(name, str) or not name:
            raise ValueError("Use a nonempty output name.")
        field_spec((name,), None)
        return MeshFields._single(name, self)

    def cartesian(
        self, *, resolution: Any = None, edges: Any = None, conservative: bool | None = None, batch_size: int = 4096
    ) -> tuple[SimArray, _Edges, bool]:
        """Return a scalar xyz array, kpc edges and periodic flag."""
        data, axes, periodic = self.as_fields().cartesian(
            resolution=resolution, edges=edges, conservative=conservative, batch_size=batch_size
        )
        return data["values"], axes, periodic


class MeshFields:
    """Several scalar samplers sharing one mesh and one stencil per point batch.

    Parameters
    ----------
    volume : VoronoiVolume | MeshIndex
        Measured Voronoi volume or prepared MeshIndex.
    method : str | None, optional
        Choose 'natural_neighbor' or 'dtfe'. Omit with prepared geometry.
    fields : Any, optional
        Individual scalar names or output-to-source mappings.
    masses : str, sequence or mapping, optional
        Joint mass selections as names or output-to-source mappings.
    bounds : array_like, optional
        Optional lower and upper xyz corners in kpc for finite natural
        neighbours. Omit with DTFE or prepared geometry.

    Returns
    -------
    MeshFields
        Named scalar samplers returning a mapping at each point batch.

    See Also
    --------
    MeshIndex : Reuse prepared geometry across field selections.

    Notes
    -----
    Use fields or masses for joint sampling. All channels share interpolation
    weights at each query position. Mass channels use m/V in Msol/kpc³ while scalar
    channels retain source units. Bare positions use kpc.

    Examples
    --------
    Let mesh be a periodic Voronoi volume with a uniform temp field of 40 K.

    >>> from pynbodyext.imaging.volume import MeshFields
    >>> import numpy as np
    >>> m = MeshFields(mesh, method="dtfe", fields={"T": "temp"})
    >>> assert np.isclose(m.sample([1.0, 1.0, 1.0])["T"], 40)
    """

    def __init__(
        self,
        volume: VoronoiVolume | MeshIndex,
        *,
        method: str | None = None,
        fields: Any = None,
        masses: Any = None,
        bounds: Any = None,
    ) -> None:
        columns, densities = field_spec(fields, masses)
        self.geometry = _geometry(volume, method, bounds)
        self._models = {name: MeshInterpolator(self.geometry, field=key) for name, key in columns}
        self._models.update({name: MeshInterpolator(self.geometry, mass=key) for name, key in densities})

    @classmethod
    def _single(cls, name: str, model: MeshInterpolator) -> MeshFields:
        result = cls.__new__(cls)
        result.geometry = model.geometry
        result._models = {name: model}
        return result

    def __getitem__(self, name: str) -> MeshInterpolator:
        """Select a scalar sampler without rebuilding geometry or recopying columns."""
        return self._models[name]

    @property
    def names(self) -> tuple[str, ...]:
        """Output columns in sampling order."""
        return tuple(self._models)

    def sample(self, points: Any, *, batch_size: int = 4096) -> dict[str, SimArray]:
        """Compute one weight matrix per batch and return separate unit-bearing arrays."""
        batch = _positive(batch_size)
        xyz = lengths_in_kpc(points)
        if xyz.shape[-1:] != (3,):
            raise ValueError("Supply xyz positions with shape (..., 3).")
        flat = np.ascontiguousarray(xyz.reshape(-1, 3))
        columns = tuple(np.asarray(model.site_values) for model in self._models.values())
        values = np.empty((len(columns), len(flat)))
        for start in range(0, len(flat), batch):
            rows = slice(start, start + batch)
            csr = self.geometry.weights(flat[rows])
            if len(columns) == 1:
                values[0, rows] = sample(csr, columns[0])
            else:
                values[:, rows] = sample_many(csr, columns)
        return {
            name: SimArray(value.reshape(xyz.shape[:-1]), self[name].site_values.units, copy=False)
            for name, value in zip(self.names, values, strict=True)
        }

    def grid(self, *, resolution: Any = None, edges: Any = None, conservative: bool | None = None) -> MeshGrid:
        """Plan an xyz grid.

        Only explicit mass columns receive conservative remapping.
        """
        has_mass = any(model._mass is not None for model in self._models.values())
        if conservative is None:
            conservative = has_mass
        if not isinstance(conservative, bool):
            raise TypeError("conservative must be a Boolean.")
        if conservative and not has_mass:
            raise ValueError("A conservative remap requires an explicit mass column.")
        sizes, fixed = grid_spec(resolution, edges)
        if fixed is None:
            assert sizes is not None
            axes = tuple(
                increasing_edges(np.linspace(a, b, n + 1), "edges")
                for (a, b), n in zip(self.geometry._extent().T, sizes, strict=True)
            )
        else:
            axes = tuple(np.asarray(e) for e in fixed)
        periodic = self.geometry._check_extent(axes, conservative)
        return MeshGrid(self, axes, periodic, conservative)

    def cartesian(
        self, *, resolution: Any = None, edges: Any = None, conservative: bool | None = None, batch_size: int = 4096
    ) -> tuple[dict[str, SimArray], _Edges, bool]:
        """Materialize a complete grid.

        Use viz.write_grid for larger targets.
        """
        grid = self.grid(resolution=resolution, edges=edges, conservative=conservative)
        ((_, block),) = grid.blocks(block_shape=grid.shape, batch_size=batch_size)
        values = {name: SimArray(a, grid.units[name], copy=False) for name, a in block.items()}
        return values, grid.edges, grid.periodic
