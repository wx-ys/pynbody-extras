"""An in-memory volume of constant or reconstructed scalar fields on Voronoi generators."""

from collections.abc import Mapping
from copy import copy
from typing import Any, Self

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.plot.image import ImageData
from pynbodyext.util.arrays import lengths_in_kpc
from pynbodyext.util.camera import Camera
from pynbodyext.util.voronoi import VoronoiIndex, scalar_column

from ._dtfe import DelaunayMesh
from .cells import CellGeometry, _domain, _geometry
from .gradients import LinearField, _midpoints, _moments, _reconstruct
from .render import RenderResult, _Reconstructor, _render_batches, _Segments
from .stars import StellarLayer
from .transfer import TransferFunction

__all__ = ["VoronoiVolume"]


class VoronoiVolume:
    """Copy scalar fields in generator order and build a reusable nearest-site index.

    Supply all sites affecting the view. Bare coordinates are physical kpc.
    The nearest site extends to the ends of a finite ray, even outside the
    convex hull. Set boxsize to a physical length or an xyz triple to use
    periodic images. The index requires distinct generators.
    """

    def __init__(self, sites: Any, *, boxsize: Any = None, **fields: Any) -> None:
        if not fields or any(not k.isidentifier() for k in fields):
            raise ValueError("Supply at least one named scalar field.")
        self._index = VoronoiIndex(sites, boxsize)
        self._fields = {key: scalar_column(value, len(self._index.sites)) for key, value in fields.items()}
        self._gradients: dict[str, LinearField] = {}
        self._cells: CellGeometry | None = None
        self._bounds: np.ndarray | None = None
        self._dtfe: DelaunayMesh | None = None

    def _delaunay(self, workers: int) -> DelaunayMesh:
        """Build the volume's immutable DTFE geometry on first use."""
        if self._dtfe is None:
            self._dtfe = DelaunayMesh(self._index, workers=workers)
        return self._dtfe

    @classmethod
    def from_gas(cls, gas: Any, *fields: str, boxsize: Any = None) -> Self:
        """Use gas['pos'] as generators and copy the named scalar arrays.

        Use this only when positions denote mesh-generating points. The box
        is never inferred from snapshot metadata. No particle arrays are kept.
        """
        if len(set(fields)) != len(fields):
            raise ValueError("Use distinct gas field names.")
        return cls(gas["pos"], boxsize=boxsize, **{key: gas[key] for key in fields})

    def __getitem__(self, name: str) -> SimArray:
        """Return the detached column in site order."""
        return self._fields[name]

    def _same_domain(self, box: np.ndarray | None) -> bool:
        if self._bounds is None or box is None:
            return self._bounds is box
        return np.array_equal(self._bounds, box)

    def cell_geometry(self, *, bounds: Any = None, indices: Any = None) -> CellGeometry:
        """Compute cell volumes, centroids and radii in physical kpc units.

        For a finite volume supply bounds=[lower_xyz, upper_xyz] containing
        all generators. Periodic scenes use their boxsize. Pass integer
        indices to measure selected cells in the complete tessellation.
        A conservative reconstruction retains its geometry for reuse.
        """
        box = self._bounds if bounds is None and self._cells is not None else _domain(self._index, bounds)
        size = len(self._index.sites)
        if indices is None:
            if self._cells is not None and self._same_domain(box):
                return self._cells
            ids = np.arange(size, dtype=np.intp)
        else:
            raw = np.asarray(indices)
            if raw.ndim != 1 or raw.dtype.kind not in "iu" or np.any((raw < 0) | (raw >= size)):
                raise ValueError("Supply a vector of valid cell indices.")
            ids = np.ascontiguousarray(raw, dtype=np.intp)
        return _geometry(self._index, box, ids)

    def with_gradients(
        self,
        *fields: str,
        gradients: Mapping[str, Any] | None = None,
        reference_points: Any = None,
        neighbors: int = 16,
        limit: bool = True,
        conservative: bool = False,
        bounds: Any = None,
        cell_integrals: Mapping[str, Any] | None = None,
    ) -> Self:
        """Reconstruct selected scalar fields on a new scene sharing the site index.

        Fit the named fields to nearby generators by inverse-distance weighted
        least squares, or pass other fields as name-to-gradient mappings.
        Gradients are (N, 3) arrays in field units per kpc unless unit-bearing.
        The scalar values refer to the generators by default. Pass (N, 3)
        reference_points to anchor them at e.g. cell centroids instead.

        With limiting, supplied gradients use the finite local field range.
        Fitted slopes also restrict the change over the longest neighbour
        baseline to the smaller margin to a local extremum. This flattens
        extrema. Set limit=False for unrestricted affine extrapolation.
        Directions unconstrained by neighbors have zero fitted derivative.
        Reconstructed columns are copied and made read-only to preserve the fit.

        With conservative=True, use cell averages at the computed volume
        centroids and limit slopes over whole cells without clipping. Supply
        finite bounds=[lower_xyz, upper_xyz] unless the volume is periodic.
        All rays must lie within finite bounds. For a density field one can
        set cell_integrals={"rho": gas["mass"]} to derive the cell averages
        from masses and measured volumes. Bare integrals use field units
        times kpc cubed. The guarantee applies to whole cells, independent
        of detector sampling, and does not make a cropped image conservative.
        """
        if not isinstance(conservative, bool):
            raise TypeError("conservative must be a Boolean.")
        result = copy(self)
        result._fields = self._fields.copy()
        radii = None
        if conservative:
            if reference_points is not None:
                raise ValueError("Conservative gradients require computed cell centroids.")
            if self._cells is None or bounds is not None:
                result._bounds = _domain(self._index, bounds)
                if self._cells is not None and not self._same_domain(result._bounds):
                    raise ValueError("Use the same bounds for all conservative fields.")
            cells = result.cell_geometry(bounds=result._bounds)
            result._cells = cells
            reference_points = cells.centroids
            radii = np.asarray(cells.radii)
            if cell_integrals is not None:
                if not isinstance(cell_integrals, Mapping):
                    raise TypeError("Supply a mapping of reconstructed fields to cell integrals.")
                for name, data in cell_integrals.items():
                    if name not in fields and (gradients is None or name not in gradients):
                        raise ValueError("Supply cell integrals only for fields being reconstructed.")
                    column = self[name]
                    total = scalar_column(data, len(column))
                    target = column.units * units.kpc**3
                    try:
                        scale = total.units.ratio(target) if units.has_unit(data) else 1.0
                    except units.UnitsException as exc:
                        raise ValueError(f"Cell integrals for {name} need units of {target}.") from exc
                    means = np.asarray(total) * scale / np.asarray(cells.volumes)
                    if not np.isfinite(means).all():
                        raise ValueError("Supply finite cell integrals and resolved cell volumes.")
                    result._fields[name] = SimArray(means, column.units, copy=False)
        elif bounds is not None or cell_integrals is not None:
            raise ValueError("Specify conservative=True to use bounds or cell integrals.")
        models = _reconstruct(self._index, result._fields, fields, gradients, reference_points, neighbors, limit, radii)
        result._gradients = self._gradients | models
        for name in models:
            value = result[name].copy()
            value.flags.writeable = False
            result._fields[name] = value
        return result

    def _trace(self, start: np.ndarray, end: np.ndarray) -> _Segments:
        if self._bounds is not None:
            low, high = self._bounds
            for xyz in (start, end):
                if np.any(xyz < low) or np.any(xyz > high):
                    raise ValueError("Ray crosses finite Voronoi bounds. Adjust camera or domain.")
        return self._index.trace(start, end)

    def _sample(self, name: str, ids: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        """Evaluate an ordered batch at physical xyz points in kpc."""
        values = np.asarray(self[name])[ids]
        if model := self._gradients.get(name):
            return model.sample(self._index, values, ids, xyz)
        return values

    def chords(self, start: Any, end: Any) -> tuple[np.ndarray, SimArray]:
        """Return ordered generator indices and physical path lengths for one ray."""
        a, b = lengths_in_kpc(start), lengths_in_kpc(end)
        if a.shape != (3,) or b.shape != (3,):
            raise ValueError("Supply two xyz positions.")
        (idx,), lengths, _, _ = self._trace(a[None], b[None])
        return idx, SimArray(lengths, "kpc", copy=False)

    def render(
        self,
        camera: Camera,
        transfer: TransferFunction,
        *,
        batch_size: int = 4096,
        samples_per_cell: int = 4,
        stars: StellarLayer | None = None,
    ) -> RenderResult:
        """Integrate gas emission and attenuated stars in observer order.

        On reconstructed fields, evaluate the transfer function at the
        midpoint of each of samples_per_cell equal parts of a chord. Increase
        this for narrow or nonlinear windows and test convergence separately.
        """
        if (
            isinstance(samples_per_cell, bool)
            or not isinstance(samples_per_cell, (int, np.integer))
            or samples_per_cell < 1
        ):
            raise ValueError("samples_per_cell must be a positive integer.")
        return _render_batches(
            camera,
            transfer,
            batch_size,
            self._fields,
            lambda first, stop: self._trace(*camera.rays(first, stop)),
            stars=stars,
            reconstruct=self._reconstructor(camera, transfer, int(samples_per_cell)),
        )

    def _reconstructor(self, camera: Camera, transfer: TransferFunction, n: int = 4) -> _Reconstructor | None:
        """Sample transfer fields on subdivisions of already traced chords."""
        if not self._gradients.keys() & set(transfer.fields):
            return None

        def reconstruct(first: int, stop: int, batch: _Segments) -> tuple[dict[str, SimArray], np.ndarray, np.ndarray]:
            (ids,), lengths, offsets, _ = batch
            if n > 1:
                ids = np.repeat(ids, n)
                lengths = np.repeat(lengths / n, n)
                offsets = offsets * n
            xyz, _ = _midpoints(*camera.rays(first, stop), lengths, offsets, directions=False)
            sample = {
                name: SimArray(self._sample(name, ids, xyz), self[name].units, copy=False) for name in transfer.fields
            }
            return sample, lengths, offsets

        return reconstruct

    def project(
        self,
        camera: Camera,
        *,
        field: str = "values",
        statistic: str = "integral",
        weight_field: str | None = None,
        batch_size: int = 4096,
    ) -> ImageData:
        """Project one physical statistic along each ray.

        Affine fields and weighted products are integrated within each cell,
        splitting at limiter bounds and weight zeros. Missing values do not
        contribute to coverage. A ray without any usable data has NaN integral
        and mean. Dispersion includes the variation within each cell. Extrema
        include both one-sided limits at cell faces. Depth selects the first
        maximum, using the midpoint of a flat peak within that cell.
        Image rows run from the lower edge upwards.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if statistic in ("std", "variance", "minimum", "maximum", "peak_depth", "weight_integral"):
            from ._observation import observe

            if weight_field is not None and statistic in ("minimum", "maximum", "peak_depth"):
                raise ValueError(f"{statistic} does not accept a weight.")
            spec = (statistic, statistic, field, weight_field)
            images, _ = observe(self, camera, (spec,), None, None, int(batch_size))
            return images[statistic]
        values = self[field]
        weights = None if weight_field is None else np.asarray(self[weight_field])
        if statistic != "mean":
            weights = None
        model = self._gradients.get(field)
        weight_model = self._gradients.get(weight_field) if weights is not None and weight_field is not None else None
        unit = {"integral": values.units * units.kpc, "coverage": units.Unit("1"), "mean": values.units}
        if statistic not in unit:
            raise ValueError(
                "Choose integral, coverage, mean, weight_integral, variance, std, minimum, maximum or peak_depth."
            )
        nx, ny = camera.resolution
        output = np.full(nx * ny, np.nan)
        for first in range(0, len(output), int(batch_size)):
            stop = min(first + int(batch_size), len(output))
            start, end = camera.rays(first, stop)
            (idx,), lengths, offsets, distance = self._trace(start, end)
            sample = np.asarray(values)[idx]
            finite = np.isfinite(sample)
            if statistic == "coverage":
                total = np.add.reduceat(np.where(finite, lengths, 0.0), offsets[:-1])
                output[first:stop] = np.clip(total / distance, 0, 1)
                continue
            if model is not None or weight_model is not None:
                mid, direction = _midpoints(start, end, lengths, offsets)
                numerator, path = _moments(
                    self._index,
                    idx,
                    mid,
                    direction,
                    lengths,
                    sample,
                    model,
                    None if weights is None else weights[idx],
                    weight_model,
                )
            else:
                path = np.where(finite, lengths, 0.0)
                if weights is not None:
                    w = weights[idx]
                    path *= np.where(np.isfinite(w) & (w > 0), w, 0.0)
                numerator = path * np.where(finite, sample, 0.0)
            total = np.add.reduceat(path, offsets[:-1])
            integral = np.add.reduceat(numerator, offsets[:-1])
            if statistic == "integral":
                output[first:stop] = np.where(total > 0, integral, np.nan)
            else:
                np.divide(integral, total, out=output[first:stop], where=total > 0)
        if camera.projection == "fisheye":
            output[~camera.valid_pixels.ravel()] = 0.0 if statistic == "coverage" else np.nan
        x, y = camera.edges
        return ImageData(
            data=output.reshape(nx, ny).T,
            x_edges=np.asarray(x),
            y_edges=np.asarray(y),
            x_units=x.units,
            y_units=y.units,
            x_label=camera.axes[0],
            y_label=camera.axes[1],
            label=statistic,
            units=unit[statistic],
        )
