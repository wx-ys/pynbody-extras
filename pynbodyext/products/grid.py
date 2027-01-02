"""Physical grid products and local HDF5 reductions."""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.values import _reject_masked, _unit, _unit_bases, _unit_text
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import array_unit_source

from ._layout import (
    _PPV_SCALARS,
    _TAGS,
    _XYZ,
    _blocks,
    _chunk_size,
    _Chunks,
    _integers_fit_float64,
    _Layout,
    _layout,
    _Path,
    _Region,
    _size,
    _validate,
)

__all__ = ["iter_product_chunks", "read_product", "reduce_product", "write_fits", "write_product"]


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
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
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
        array_unit_source(source)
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


def _integer_mask(file: Any, key: str) -> Any:
    """Integer fields can carry missing cells only through a separate mask."""
    ds = file[key]
    name = f"_masks/{key}"
    if ds.dtype.kind not in "iu" or name not in file:
        return None
    mask = file[name]
    if mask.shape != ds.shape or mask.dtype.kind != "b":
        raise ValueError("Inconsistent integer field mask.")
    return mask


def _read_field(file: Any, key: str, slices: _Region) -> Any:
    ds = file[key]
    data = SimArray(ds[slices], ds.attrs["units"])
    mask = _integer_mask(file, key)
    if mask is not None:
        invalid = mask[slices]
        if invalid.any():
            return np.ma.array(data, mask=invalid, copy=False)
    return data


def _read(file: Any, grid: _Layout, slices: _Region) -> dict[str, Any]:
    data = _read_field(file, grid.field, slices)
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
    Cropping retains the original coordinate frame. A crop containing
    masked integer labels returns a MaskedArray with a SimArray data view.

    Supply one forward, unit-step slice per axis in bin order. Retain the
    matching outer cell edges and expose the data as values and its field name.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
    >>> from pynbodyext.properties import write_product
    >>> path = folder / "t.h5"
    >>> write_product(grid, path, field="T")
    >>> from pynbodyext.properties import read_product
    >>> assert read_product(path)["values"].tolist() == [[1.0, 3.0]]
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
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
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


def _accumulate(total: Any, correction: Any, terms: np.ndarray) -> tuple[Any, Any]:
    """Carry Neumaier's correction along the collapsed axis, across I/O boundaries."""
    with np.errstate(invalid="ignore"):
        for value in terms:
            updated = total + value
            residual = np.where(np.abs(total) >= np.abs(value), (total - updated) + value, (value - updated) + total)
            # A finite term following infinity must leave the signed infinity intact.
            correction = correction + np.where(np.isfinite(updated), residual, 0.0)
            total = updated
    return total, correction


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
    cell width including on nonuniform grids. Non-finite and masked samples
    propagate. A compensated float64 sum follows the same axis order across
    all chunk sizes. It cannot recover overflow or rounding in individual terms.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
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
        correction = np.zeros_like(out)
        mask = _integer_mask(file, grid.field)
        ds = file[grid.field]
        unit = units.Unit(ds.attrs["units"])
        width = np.diff(np.asarray(grid.edges[axis]))
        if reduction == "integral":
            unit = unit * grid.edges[axis].units
        for block in _blocks(region, _chunk_size(chunks, grid.shape)):
            values = np.asarray(ds[block], dtype=float)
            if mask is not None:
                values[mask[block]] = np.nan
            if reduction == "integral":
                weights = width[block[axis]]
                values *= weights.reshape(tuple(len(weights) if i == axis else 1 for i in range(len(shape))))
            target = tuple(
                slice(b.start - r.start, b.stop - r.start)
                for i, (r, b) in enumerate(zip(region, block, strict=True))
                if i != axis
            )
            out[target], correction[target] = _accumulate(out[target], correction[target], np.moveaxis(values, axis, 0))
        out += correction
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
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
    >>> from pynbodyext.properties import write_fits
    >>> write_fits(grid, folder / "t.fits", field="T")
    >>> assert (folder / "t.fits").stat().st_size % 2880 == 0
    """
    grid = _layout(result, field)
    source = result[grid.field]
    data = _validate(source, grid.shape)
    _check_fits_precision(data)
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


def _check_fits_precision(data: np.ndarray) -> None:
    if not _integers_fit_float64(data):
        raise ValueError("FITS float64 images cannot preserve these integer values. Use HDF5.")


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
