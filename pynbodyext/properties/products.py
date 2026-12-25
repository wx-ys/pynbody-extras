"""Physical grid products, local HDF5 reductions and isotropic spatial spectra."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from os import PathLike
from typing import Any, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import BinAxis, PostprocessorBase
from pynbodyext.calculate.bins._values import (
    _reject_masked as _reject_masked,
    _unit as _unit,
    _unit_bases as _unit_bases,
    _unit_text as _unit_text,
)
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

__all__ = [
    "PowerSpectrum",
    "iter_product_chunks",
    "power_spectrum",
    "read_product",
    "reduce_product",
    "write_fits",
    "write_product",
]

_Path: TypeAlias = str | PathLike[str]
_Region: TypeAlias = tuple[slice, ...]
_Chunks: TypeAlias = tuple[int, ...]
_XYZ = ("x", "y", "z")
_TAGS = ("los_axis", "weight_field", "temperature_field", "method")
_PPV_SCALARS = ("atomic_mass", "systemic_velocity", "instrumental_sigma")


def _edge(name: str, values: Any) -> SimArray:
    _reject_masked(values)
    unit = "kpc" if name in _XYZ else "km s^-1" if name == "velocity" else _unit(values)
    edge = _boundaries(values.in_units(unit) if units.has_unit(values) else values, name)
    if len(edge) < 2:
        raise ValueError("An axis needs at least two edges.")
    return SimArray(edge, unit)


@dataclass(frozen=True)
class _Layout:
    field: str
    axes: tuple[str, ...]
    edges: tuple[SimArray, ...]

    @property
    def shape(self) -> _Chunks:
        return tuple(len(e) - 1 for e in self.edges)

    def region(self, region: _Region | None) -> _Region:
        if region is None:
            return tuple(slice(0, n) for n in self.shape)
        if len(region) != len(self.axes) or any(not isinstance(i, slice) or i.step not in (None, 1) for i in region):
            raise ValueError("Provide one contiguous, forward slice per axis.")
        result = tuple(slice(*i.indices(n)[:2]) for i, n in zip(region, self.shape, strict=True))
        if any(i.start >= i.stop for i in result):
            raise ValueError("Every selected axis must be nonempty.")
        return result

    def regular_steps(self) -> np.ndarray:
        steps = []
        for e in self.edges:
            dx = np.diff(np.asarray(e))
            if not np.allclose(dx, dx.mean(), rtol=1e-9, atol=0):
                raise ValueError("Linear coordinates require uniform spacing along each axis.")
            steps.append(dx.mean())
        return np.array(steps)


def _layout(result: Mapping[str, Any], field: str | None) -> _Layout:
    if field is None:
        field = result.get("product_field", "cube" if "cube" in result else "values")
    if (
        not isinstance(field, str)
        or not field.isidentifier()
        or field in _PPV_SCALARS
        or field in _TAGS
        or field in {"axes", "edges", "product_field", "periodic", "include_rightmost"}
        or field.endswith(("_axis", "_edges"))
    ):
        raise ValueError("Supply a valid scalar field name.")
    if "axes" in result:
        names = tuple(result["axes"])
        edges = tuple(result["edges"])
    else:
        names = (result["x_axis"], result["y_axis"])
        edges = (result["x_edges"], result["y_edges"])
        if field == "cube":
            names += ("velocity",)
            edges += (result["velocity_edges"],)
    if (
        not names
        or len(names) != len(edges)
        or len(names) > 4
        or any(not isinstance(x, str) or not x.isidentifier() for x in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Provide one to four distinct names with matching physical edges.")
    return _Layout(field, names, tuple(_edge(name, e) for name, e in zip(names, edges, strict=True)))


def _validate(data: Any, shape: _Chunks) -> np.ndarray:
    _reject_masked(data)
    array = np.asarray(data)
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real scalar field with shape {shape}.")
    return array


def _size(region: _Region) -> _Chunks:
    return tuple(i.stop - i.start for i in region)


def _chunk_size(chunks: _Chunks | None, shape: _Chunks) -> _Chunks:
    if chunks is None:
        side = int(2 ** (18 // len(shape)))
        chunks = (side,) * len(shape)
    if len(chunks) != len(shape):
        raise ValueError("Specify a chunk length for every axis.")
    for size in chunks:
        check_integer(size, "chunk size")
    return tuple(min(int(x), n) for x, n in zip(chunks, shape, strict=True))


def _blocks(region: _Region, chunks: _Chunks) -> Iterator[_Region]:
    starts = [range(i.start, i.stop, c) for i, c in zip(region, chunks, strict=True)]
    for origin in product(*starts):
        yield tuple(slice(k, min(k + c, i.stop)) for k, c, i in zip(origin, chunks, region, strict=True))


def _write_layout(file: Any, grid: _Layout, result: Mapping[str, Any]) -> None:
    file.attrs["complete"] = False
    file.attrs["product_field"] = grid.field
    file.attrs["axes"] = grid.axes
    file.attrs["periodic"] = bool(result.get("periodic", False))
    for i, edge in enumerate(grid.edges):
        file.create_dataset(f"axis{i}_edges", data=np.asarray(edge)).attrs["units"] = _unit_text(edge.units)
    if "include_rightmost" in result:
        file.attrs["include_rightmost"] = result["include_rightmost"]
    for key in _TAGS:
        if key in result:
            file.attrs[key] = result[key]
    for key in _PPV_SCALARS:
        if key in result:
            _reject_masked(result[key])
            file.create_dataset(key, data=np.asarray(result[key])).attrs["units"] = _unit_text(_unit(result[key]))


def write_product(
    result: Mapping[str, Any], path: _Path, *, field: str | None = None, chunks: _Chunks | None = None
) -> None:
    """Stream one scalar field to a new chunked HDF5 file.

    Parameters
    ----------
    result : mapping
        Grid with axes, edges and scalar data.
    path : str or Path
        New output path.
    field : str, optional
        Scalar field name.
    chunks : sequence of int, optional
        Block shape in grid order.

    Returns
    -------
    None
        Writes a new HDF5 file.

    See Also
    --------
    read_product : Load the saved grid.

    Notes
    -----
    Each axis needs one more edge than cells. Storage chunks leave cell values unchanged.

    Accept a projected map, PPV cube, or mapping with axes and edges in bin
    order. The field defaults to cube or values. For out-of-core creation it
    may be a callable accepting a tuple of global slices and returning one
    block. Block dtype and units must remain consistent. Spatial coordinates
    are physical kpc and velocity is km/s. A failed producer leaves an
    explicitly incomplete file which readers reject.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]),
    ...         "T": SimArray([[1., 3.]], "K")}
    >>> from pynbodyext.properties import write_product
    >>> path = folder / "t.h5"
    >>> write_product(grid, path, field="T")
    >>> assert path.stat().st_size > 0
    """
    import h5py

    grid = _layout(result, field)
    source = result[grid.field]
    if not callable(source):
        _reject_masked(source)
        if not hasattr(source, "shape"):
            source = np.asarray(source)
        if source.shape != grid.shape:
            raise ValueError(f"Expected a field with shape {grid.shape}.")
    size = _chunk_size(chunks, grid.shape)
    with h5py.File(path, "x") as file:
        _write_layout(file, grid, result)
        dataset = None
        for slices in _blocks(grid.region(None), size):
            block = source(slices) if callable(source) else source[slices]
            data = _validate(block, _size(slices))
            if dataset is None:
                unit = _unit(block)
                dataset = file.create_dataset(grid.field, shape=grid.shape, dtype=data.dtype, chunks=size)
                dataset.attrs["units"] = _unit_text(unit)
            elif unit != _unit(block) or data.dtype != dataset.dtype:
                raise ValueError("All blocks must have the same dtype and units.")
            dataset[slices] = data
        file.attrs["complete"] = True


def _read_layout(file: Any, field: str | None, *, allow_vector: bool = False) -> _Layout:
    if not file.attrs.get("complete", True):
        raise ValueError("Incomplete grid product.")
    if "product_field" in file.attrs:
        name = file.attrs["product_field"]
        axes = tuple(file.attrs["axes"])
        keys = tuple(f"axis{i}_edges" for i in range(len(axes)))
    else:
        # The original write_ppv layout stores both spatial axes and the
        # velocity axis explicitly, without a separate field descriptor.
        name = "cube"
        axes = (file.attrs["x_axis"], file.attrs["y_axis"], "velocity")
        keys = ("x_edges", "y_edges", "velocity_edges")
    if field is not None and field in file.attrs.get("product_fields", ()):
        name = field
    if field is not None and name != field:
        raise ValueError(f"This file stores field {name!r}.")
    edges = tuple(SimArray(file[key][:], file[key].attrs["units"]) for key in keys)
    grid = _layout({"axes": axes, "edges": edges}, name)
    if file[name].shape != grid.shape and not (allow_vector and file[name].shape == (*grid.shape, 3)):
        raise ValueError("Stored shape and axis lengths differ.")
    return grid


def _coordinates(
    result: dict[str, Any], grid: _Layout, slices: _Region, edges: tuple[SimArray, ...], right: Any
) -> None:
    # A cut through an interior edge cannot claim the next cell's lower boundary.
    result["include_rightmost"] = tuple(
        bool(inclusive and part.stop == n) for part, n, inclusive in zip(slices, grid.shape, right, strict=True)
    )
    for i, name in enumerate(grid.axes):
        if name == "velocity":
            result["velocity_edges"] = edges[i]
        elif i < len(_XYZ):
            result[_XYZ[i] + "_edges"] = edges[i]
            result[_XYZ[i] + "_axis"] = name
    if len(edges) >= 2 and all(n in _XYZ for n in grid.axes[:2]) and grid.field != "pixel_area":
        area = np.outer(np.diff(np.asarray(edges[0])), np.diff(np.asarray(edges[1])))
        result["pixel_area"] = SimArray(area, "kpc^2")


def _read(file: Any, grid: _Layout, slices: _Region) -> dict[str, Any]:
    ds = file[grid.field]
    data = SimArray(ds[slices], ds.attrs["units"])
    edges = tuple(edge[i.start : i.stop + 1] for edge, i in zip(grid.edges, slices, strict=True))
    result: dict[str, Any] = {
        "product_field": grid.field,
        "axes": grid.axes,
        "edges": edges,
        "values": data,
        grid.field: data,
        "periodic": bool(file.attrs.get("periodic", False)) and slices == grid.region(None),
    }
    _coordinates(result, grid, slices, edges, file.attrs.get("include_rightmost", (True,) * len(grid.axes)))
    for key in _TAGS:
        if key in file.attrs:
            result[key] = file.attrs[key]
    for key in _PPV_SCALARS:
        if key in file:
            result[key] = SimArray(file[key][()], file[key].attrs["units"])
    return result


def read_product(path: _Path, region: _Region | None = None, *, field: str | None = None) -> dict[str, Any]:
    """Read an HDF5 product or write_ppv file, loading only the selected cells.

    Parameters
    ----------
    path : str or Path
        Input product file.
    region : tuple of slices, optional
        Subvolume in axis order.
    field : str, optional
        Scalar field name.

    Returns
    -------
    dict
        Values and geometry of the selected region.

    See Also
    --------
    iter_product_chunks : Process larger regions in blocks.

    Notes
    -----
    Cropping retains the original coordinate frame.

    Supply one forward, unit-step slice per axis in bin order. Retain the
    matching outer cell edges and expose the data as values and its field name.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]),
    ...         "T": SimArray([[1., 3.]], "K")}
    >>> from pynbodyext.properties import write_product
    >>> path = folder / "t.h5"
    >>> write_product(grid, path, field="T")
    >>> from pynbodyext.properties import read_product
    >>> assert read_product(path)["values"].tolist() == [[1., 3.]]
    """
    import h5py

    with h5py.File(path, "r") as file:
        grid = _read_layout(file, field)
        return _read(file, grid, grid.region(region))


def iter_product_chunks(
    path: _Path, chunks: _Chunks | None = None, *, region: _Region | None = None, field: str | None = None
) -> Iterator[tuple[_Region, dict[str, Any]]]:
    """Yield global slices and detached, edge-aware HDF5 blocks in bin order.

    Parameters
    ----------
    path : str or Path
        Input product file.
    chunks : sequence of int, optional
        Block shape in grid order.
    region : tuple of slices, optional
        Subvolume in axis order.
    field : str, optional
        Scalar field name.

    Yields
    ------
    tuple
        Global slices and a mapping with data and cell edges.

    See Also
    --------
    read_product : Load a region in one read.

    Notes
    -----
    The last block on each axis may be smaller than the requested size.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]),
    ...         "T": SimArray([[1., 3.]], "K")}
    >>> from pynbodyext.properties import write_product
    >>> path = folder / "t.h5"
    >>> write_product(grid, path, field="T")
    >>> from pynbodyext.properties import iter_product_chunks
    >>> assert len(list(iter_product_chunks(path, (1, 1)))) == 2
    """
    import h5py

    with h5py.File(path, "r") as file:
        grid = _read_layout(file, field)
        for slices in _blocks(grid.region(region), _chunk_size(chunks, grid.shape)):
            yield slices, _read(file, grid, slices)


def reduce_product(
    path: _Path,
    axis: int | str,
    *,
    reduction: str = "sum",
    chunks: _Chunks | None = None,
    region: _Region | None = None,
    field: str | None = None,
) -> SimArray:
    """Collapse one physical axis, holding only one HDF5 block and the output.

    Parameters
    ----------
    path : str or Path
        Input product file.
    axis : int or str
        Dimension to collapse.
    reduction : {'sum', 'mean', 'integral'}, optional
        Accumulation convention.
    chunks : sequence of int, optional
        Block shape in grid order.
    region : tuple of slices, optional
        Subvolume in axis order.
    field : str, optional
        Scalar field name.

    Returns
    -------
    SimArray
        Reduced values on the remaining axes.

    See Also
    --------
    read_product : Retrieve unreduced field values.

    Notes
    -----
    The integral is Σ fᵢ Δxᵢ and carries the unit of the collapsed coordinate as a factor.

    Use sum for channel integrals, mean for an unweighted cell mean, and
    integral for samples per unit coordinate. The latter multiplies by each
    cell width including on nonuniform grids. Non-finite inputs propagate.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]),
    ...         "T": SimArray([[1., 3.]], "K")}
    >>> from pynbodyext.properties import write_product
    >>> path = folder / "t.h5"
    >>> write_product(grid, path, field="T")
    >>> from pynbodyext.properties import reduce_product
    >>> assert float(reduce_product(path, "y", reduction="sum")[0]) == 4
    """
    import h5py

    if reduction not in ("sum", "mean", "integral"):
        raise ValueError("Choose sum, mean or integral.")
    with h5py.File(path, "r") as file:
        grid = _read_layout(file, field)
        if isinstance(axis, str):
            axis = grid.axes.index(axis)
        check_integer(axis, "axis", minimum=0)
        if axis >= len(grid.axes):
            raise ValueError("axis is out of bounds.")
        region = grid.region(region)
        shape = _size(region)
        out = np.zeros(shape[:axis] + shape[axis + 1 :])
        ds = file[grid.field]
        unit = units.Unit(ds.attrs["units"])
        width = np.diff(np.asarray(grid.edges[axis]))
        if reduction == "integral":
            unit = unit * grid.edges[axis].units
        for block in _blocks(region, _chunk_size(chunks, grid.shape)):
            values = np.asarray(ds[block], dtype=float)
            if reduction == "integral":
                weights = width[block[axis]]
                values *= weights.reshape(tuple(len(weights) if i == axis else 1 for i in range(len(shape))))
            target = tuple(
                slice(b.start - r.start, b.stop - r.start)
                for i, (r, b) in enumerate(zip(region, block, strict=True))
                if i != axis
            )
            out[target] += values.sum(axis=axis)
        if reduction == "mean":
            out /= shape[axis]
        return SimArray(out, unit)


def _fits_card(key: str, value: Any) -> str:
    if isinstance(value, bool):
        field = ("T" if value else "F").rjust(20)
    elif isinstance(value, str):
        field = "'" + value.replace("'", "''").ljust(8) + "'"
    elif isinstance(value, float):
        field = f"{value:20.16G}"
    else:
        field = f"{value!s:>20}"
    card = f"{key:<8}= {field}"
    if len(card) > 80 or not card.isascii() or not card.isprintable():
        raise ValueError(f"Cannot represent {key} as a single FITS card.")
    return card.ljust(80)


def _fits_unit(unit: Any) -> str:
    # Avoid writing a cosmological factor as a time unit in FITS.
    if any(s.partition("**")[0] in {"a", "h", "aform"} for s in str(unit.irrep()).split()):
        raise ValueError("Convert cosmological quantities to physical units before FITS export.")
    parts = []
    for token in _unit_bases(unit).split():
        base, _, power = token.partition("**")
        if "/" in power:
            power = f"({power})"
        parts.append(("solMass" if base == "Msol" else base) + power)
    return " ".join(parts)


def write_fits(result: Mapping[str, Any], path: _Path, *, field: str | None = None) -> None:
    """Write a new float64 FITS primary array with separable linear WCS.

    Parameters
    ----------
    result : mapping
        Grid with axes, edges and scalar data.
    path : str or Path
        New output path.
    field : str, optional
        Scalar field name.

    Returns
    -------
    None
        Creates a FITS image.

    See Also
    --------
    read_fields : Restore the grid in bin order.

    Notes
    -----
    Uniform spacing is required so a single increment can describe each axis.

    FITS axis one corresponds to the first bin axis, with pixel one at
    the first cell centre. A FITS reader returning C-order arrays sees
    reversed dimensions. Coordinates are physical, with no assumed sky
    projection or spectral reference frame. Use HDF5 for uneven axes.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]),
    ...         "T": SimArray([[1., 3.]], "K")}
    >>> from pynbodyext.properties import write_fits
    >>> write_fits(grid, folder / "t.fits", field="T")
    >>> assert (folder / "t.fits").stat().st_size % 2880 == 0
    """
    grid = _layout(result, field)
    source = result[grid.field]
    data = _validate(source, grid.shape)
    steps = grid.regular_steps()
    cards = [_fits_card("SIMPLE", True), _fits_card("BITPIX", -64), _fits_card("NAXIS", data.ndim)]
    cards.extend(_fits_card(f"NAXIS{i}", n) for i, n in enumerate(data.shape, 1))
    cards.append(_fits_card("BTYPE", grid.field))
    unit = _unit(source)
    factor = unit.ratio("1") if unit.is_dimensionless() else float(unit)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("FITS requires a positive, finite unit scale.")
    if not unit.is_dimensionless():
        cards.append(_fits_card("BUNIT", _fits_unit(unit)))
    cards.extend(_fits_axes(grid, steps))
    with open(path, "xb") as file:
        _write_image(file, cards, data, factor)


def _fits_axes(grid: _Layout, steps: np.ndarray, *, spectral: bool = False) -> list[str]:
    cards = []
    for i, (name, edge, step) in enumerate(zip(grid.axes, grid.edges, steps, strict=True), 1):
        cards.append(_fits_card(f"CTYPE{i}", "VELO" if spectral and name == "velocity" else "LINEAR"))
        cards.append(_fits_card(f"CNAME{i}", name))
        scale = edge.units.ratio("1") if edge.units.is_dimensionless() else float(edge.units)
        if not edge.units.is_dimensionless():
            cards.append(_fits_card(f"CUNIT{i}", _fits_unit(edge.units)))
        cards.append(_fits_card(f"CRPIX{i}", 1.0))
        cards.append(_fits_card(f"CRVAL{i}", float((edge[0] + step / 2) * scale)))
        cards.append(_fits_card(f"CDELT{i}", float(step * scale)))
    return cards


def _write_image(file: Any, cards: list[str], data: np.ndarray, factor: float) -> None:
    header = ("".join(cards) + "END").encode("ascii")
    file.write(header + b" " * (-len(header) % 2880))
    # The first axis must vary fastest on disk. Iterate over bounded
    # buffers to avoid a second full-size, transposed copy of the cube.
    with np.nditer(data, flags=["external_loop", "buffered"], order="F", buffersize=65536) as iterator:
        for block in iterator:
            file.write((np.asarray(block, dtype=float) * factor).astype(">f8").tobytes())
    file.write(b"\0" * (-(data.size * 8) % 2880))


def _k_axis(k_edges: Any, frequency: list[np.ndarray]) -> BinAxis:
    if k_edges is None:
        dk = min((abs(k[1]) for k in frequency if len(k) > 1), default=1.0)
        kmax = np.linalg.norm([np.abs(k).max() for k in frequency])
        # A very thin dimension can place adjacent modes many millions
        # of fundamental steps apart. Bound the number of default shells.
        dk = max(dk, kmax / max(map(len, frequency)))
        edges = np.arange(int(kmax / dk) + 2) * dk
    else:
        if isinstance(k_edges, (tuple, list)):
            k_edges = [_scalar(edge, "kpc^-1", "k_edges") for edge in k_edges]
        elif units.has_unit(k_edges):
            k_edges = k_edges.in_units("kpc^-1")
        edges = _boundaries(k_edges, "k_edges")
        if len(edges) < 2 or edges[0] < 0:
            raise ValueError("Supply at least two nonnegative k_edges.")
    return BinAxis("k", "k", edges[:-1], edges[1:])


def power_spectrum(
    result: Mapping[str, Any], k_edges: Any = None, *, field: str | None = None, subtract_mean: bool = True
) -> dict[str, Any]:
    """Isotropic auto spectrum of a finite scalar array on a uniform spatial grid.

    Parameters
    ----------
    result : mapping
        Finite scalar values with uniform spatial edges and axis names in bin order.
    k_edges : array-like, optional
        Increasing shell boundaries in inverse kpc. Omit for automatic bins.
    field : str, optional
        Name of the scalar array to transform.
    subtract_mean : bool
        Remove the grid mean before transforming, default True.

    Returns
    -------
    dict
        Per-shell count, mean k, power and variance contribution, plus k_edges. Power units are
        field units squared times kpc to the grid dimension.

    See Also
    --------
    read_product : Retrieve a complete uniform field before transforming.

    Notes
    -----
    The FFT assumes periodic boundaries. Treating a cutout as periodic can mix modes across
    artificial edges.

    Use the periodic Fourier convention k=2 pi n/L in inverse kpc. Shell
    means use P(k)=V |FFT(f)/N|², with V the length, area or volume.
    The optional k_edges also use inverse kpc and include the last right
    edge. Output counts include both signs of conjugate modes, DC and
    any Nyquist planes. Empty shells have zero variance and undefined
    power and mean k. Over all modes, summed variance recovers the field
    variance, or the mean square if subtract_mean=False. The global FFT
    needs its input and a half-complex transform in memory.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import power_spectrum
    >>> grid = {"axes": ("x",), "edges": ([0, 1, 2, 3, 4],), "values": np.array([1., 3., 1., 3.])}
    >>> spectrum = power_spectrum(grid)
    >>> assert spectrum["count"].sum() == 4
    >>> assert np.isclose(spectrum["variance"].sum(), 1)
    """
    if not isinstance(subtract_mean, bool):
        raise ValueError("subtract_mean must be boolean.")
    _reject_masked(k_edges)
    grid = _layout(result, field)
    if not all(label in _XYZ for label in grid.axes):
        raise ValueError("Power spectra require spatial axes only.")
    steps = grid.regular_steps()
    source = result[grid.field]
    data = _validate(source, grid.shape).astype(float, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Power spectra require finite data.")
    if subtract_mean:
        data = data - data.mean()
    fft = np.fft.rfftn(data, norm="forward")
    freq = [2 * np.pi * np.fft.fftfreq(n, d=step) for n, step in zip(grid.shape, steps, strict=True)]
    freq[-1] = 2 * np.pi * np.fft.rfftfreq(grid.shape[-1], d=steps[-1])
    bins = _k_axis(k_edges, freq)
    # A real transform stores just one of the conjugates away from DC
    # and the Nyquist plane. Count full-complex modes exactly once.
    multiplicity = np.full(fft.shape[-1], 2, dtype=np.int64)
    multiplicity[0] = 1
    if grid.shape[-1] % 2 == 0:
        multiplicity[-1] = 1
    count = np.zeros(bins.nbins, dtype=np.int64)
    variance = np.zeros(bins.nbins)
    sum_k = np.zeros(bins.nbins)
    region = tuple(slice(0, n) for n in fft.shape)
    for block in _blocks(region, _chunk_size(None, fft.shape)):
        axes = np.ix_(*(k[s] for k, s in zip(freq, block, strict=True)))
        radial = np.sqrt(sum(k**2 for k in axes)).ravel()
        group, inside = bins.assign(radial)
        idx = group[inside]
        weight = np.broadcast_to(multiplicity[block[-1]], _size(block)).ravel()[inside]
        count += np.bincount(idx, weights=weight, minlength=bins.nbins).astype(np.int64)
        sum_k += np.bincount(idx, weights=weight * radial[inside], minlength=bins.nbins)
        variance += np.bincount(idx, weights=weight * np.abs(fft[block].ravel()[inside]) ** 2, minlength=bins.nbins)
    volume = np.prod(steps) * data.size
    mean_k = np.divide(sum_k, count, out=np.full_like(sum_k, np.nan), where=count > 0)
    power = np.divide(variance * volume, count, out=np.full_like(variance, np.nan), where=count > 0)
    squared = _unit(source) ** 2
    return {
        "k_edges": SimArray(bins.edges, "kpc^-1"),
        "k": SimArray(mean_k, "kpc^-1"),
        "count": count,
        "power": SimArray(power, squared * units.kpc**data.ndim),
        "variance": SimArray(variance, squared),
    }


@PostprocessorBase.dataclass
class PowerSpectrum(PostprocessorBase[dict[str, Any]]):
    """Apply power_spectrum to a gridded source within a calculator graph.

    Parameters
    ----------
    k_edges : array-like, optional
        Shell boundaries in angular wave number.
    field : str, optional
        Scalar grid component.
    subtract_mean : bool, optional
        Remove the uniform mode before transforming.
    source : calculator
        Produces a regular grid.

    Returns
    -------
    dict
        Spectral densities and shell contributions to the mean square.

    See Also
    --------
    power_spectrum : Analyze a detached grid.

    Notes
    -----
    Fourier modes assume periodic boundaries. Finite map windows redistribute power between
    shells.

    Examples
    --------
    Use a snapshot gas with two particles at x = 0 and 1000 pc.
    Three equal bins have counts 1, 1, 0 and population variance 2/9.

    >>> import numpy as np
    >>> from pynbodyext.properties import ChunkedProfile, PowerSpectrum
    >>> grid = ChunkedProfile({"x": [-500, 500, 1500, 2500]})
    >>> spectrum = PowerSpectrum(source=grid, field="count")(gas)
    >>> assert np.isclose(spectrum["variance"].sum(), 2/9)
    """

    signature_name = "pynbodyext.properties.PowerSpectrum"

    k_edges: Any = None
    field: str | None = None
    subtract_mean: bool = True

    def __post_init__(self) -> None:
        _reject_masked(self.k_edges)
        freeze_axis(self, "k_edges")

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Measure shell-averaged Fourier power for the selected grid field with optional mean subtraction."""
        return power_spectrum(value, self.k_edges, field=self.field, subtract_mean=self.subtract_mean)
