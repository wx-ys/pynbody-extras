"""Aligned image and cube fields in chunked HDF5 or FITS image extensions."""

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.values import _reject_masked, _unit, _unit_text
from pynbodyext.util.arrays import array_unit_source, scalar_in_units as _scalar, scaled_values

from ._layout import _PPV_SCALARS, _TAGS, _chunk_size, _integers_fit_float64, _Layout, _layout, _Path, _Region
from .grid import (
    _check_fits_precision,
    _coordinates,
    _fits_axes,
    _fits_card,
    _fits_unit,
    _read,
    _read_field,
    _read_layout,
    _write_image,
    _write_layout,
)

__all__ = ["write_fields", "read_fields", "sky_coordinates"]

_RESERVED = {"fields", "masks", "uncertainties", "sky", "pixel_area", "_masks", "_uncertainties"}
_ROLES = ("data", "masks", "uncertainties")
_Map = Mapping[str, Any]


def _pair(value: Any, unit: str) -> np.ndarray:
    _reject_masked(value)
    array_unit_source(value)
    a = np.asarray(value.in_units(unit) if units.has_unit(value) else value)
    if a.shape != (2,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Supply two finite coordinates in {unit}.")
    return a.astype(float)


def _sky(grid: _Layout, sky: _Map) -> dict[str, Any]:
    if (
        len(grid.axes) < 2
        or not isinstance(sky, Mapping)
        or not {"center", "angular_scale"} <= sky.keys() <= {"center", "angular_scale", "origin"}
    ):
        raise ValueError("Give a center and angular_scale for two spatial axes, with optional origin.")
    for edge in grid.edges[:2]:
        edge.units.ratio("kpc")
    center = _pair(sky["center"], "deg")
    origin = _pair(sky.get("origin", (0, 0)), "kpc")
    scale = _scalar(sky["angular_scale"], "kpc arcsec^-1", "angular_scale")
    if scale <= 0 or abs(center[1]) >= 90:
        raise ValueError("Use a positive angular scale and a nonpolar declination in degrees.")
    center[0] %= 360
    return {
        "center": SimArray(center, "deg"),
        "origin": SimArray(origin, "kpc"),
        "angular_scale": SimArray(scale, "kpc arcsec^-1"),
    }


def sky_coordinates(result: _Map, pixels: Any) -> SimArray:
    """ICRS (RA, Dec) in degrees at zero-based bin-order pixel centers.

    Parameters
    ----------
    result : mapping
        Grid with sky center and angular scale.
    pixels : array-like
        Pairs of horizontal and vertical bin indices.

    Returns
    -------
    SimArray
        Right ascension and declination in degrees.

    See Also
    --------
    write_fields : Persist sky geometry with the data.

    Notes
    -----
    Inverse tangent-plane projection maps the physical origin to the supplied reference
    direction.

    Axis one runs toward decreasing RA, axis two toward increasing Dec.
    The tangent point is at the given physical origin. Supply integer
    indices of shape (..., 2), including for cubes with a velocity axis.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import sky_coordinates
    >>> grid = {
    ...     "axes": ("x", "y"),
    ...     "edges": ([-1, 1], [-1, 1]),
    ...     "values": np.zeros((1, 1)),
    ...     "sky": {"center": (15.0, 30.0), "angular_scale": "1 kpc arcsec^-1"},
    ... }
    >>> assert np.allclose(sky_coordinates(grid, [0, 0]), [15, 30])
    """
    if result.get("sky") is None:
        raise ValueError("A sky geometry is required.")
    grid = _layout(result, None)
    sky = _sky(grid, result["sky"])
    _reject_masked(pixels)
    if isinstance(pixels, (list, tuple)) and any(
        np.asarray(v).dtype.kind not in "iu" for v in np.asarray(pixels, dtype=object).flat
    ):
        raise ValueError("Supply in-bounds integer pixel pairs.")
    p = np.asarray(pixels)
    if p.shape[-1:] != (2,) or p.dtype.kind not in "iu" or np.any(p < 0) or np.any(p >= grid.shape[:2]):
        raise ValueError("Supply in-bounds integer pixel pairs.")
    angles = []
    for i, edge in enumerate(grid.edges[:2]):
        e = np.asarray(edge.in_units("kpc"))
        center = ((e[1:] + e[:-1]) * 0.5)[p[..., i]]
        angles.append(np.deg2rad((center - float(sky["origin"][i])) / (3600 * float(sky["angular_scale"]))))
    x, y = -angles[0], angles[1]
    ra, dec = np.deg2rad(np.asarray(sky["center"]))
    h = np.cos(dec) - y * np.sin(dec)
    lon = ra + np.arctan2(x, h)
    lat = np.arctan2(np.sin(dec) + y * np.cos(dec), np.hypot(h, x))
    return SimArray(np.stack((np.rad2deg(lon) % 360, np.rad2deg(lat)), axis=-1), "deg")


def _names(fields: Sequence[str]) -> tuple[str, ...]:
    if (
        isinstance(fields, str)
        or not fields
        or any(not isinstance(k, str) or not k.isidentifier() or k in _RESERVED for k in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("Choose distinct field names.")
    return tuple(fields)


def _columns(source: Any, shape: tuple[int, ...], mask: Any, error: Any) -> dict[str, Any]:
    a = np.asarray(array_unit_source(source))
    if a.shape not in (shape, (*shape, 3)) or a.dtype.kind not in "iuf":
        raise ValueError(f"Expected a scalar or xyz vector field on {shape}.")
    invalid = np.ma.getmaskarray(source).copy()
    if mask is not None:
        _reject_masked(mask)
        m = np.asarray(array_unit_source(mask))
        if m.dtype.kind != "b" or m.shape not in (shape, a.shape):
            raise ValueError("Use a Boolean cell or component mask.")
        invalid |= m[..., None] if m.ndim < a.ndim else m
    # np.ma.array(SimArray(...)) retains units on its .data view only.
    unit = _unit(source.data if np.ma.isMaskedArray(source) and not units.has_unit(source) else source)
    out = {}
    missing = invalid.any()
    if mask is not None or missing:
        out["masks"] = invalid
    if missing:
        # Scrub hidden labels before testing whether a NaN representation
        # is lossless for every supported cell.
        if a.dtype.kind in "iu":
            a = np.where(invalid, 0, a)
        if _integers_fit_float64(a):
            a = np.where(invalid, np.nan, a)
    out["data"] = SimArray(a, unit)
    if error is not None:
        _reject_masked(error)
        raw = np.asarray(array_unit_source(error))
        if raw.shape != a.shape or raw.dtype.kind not in "iuf":
            raise ValueError("Uncertainties must match the field shape.")
        err = scaled_values(raw, _unit(error).ratio(unit))
        if np.any(err[~invalid] < 0) or np.isinf(err[~invalid]).any():
            raise ValueError("Uncertainties must be nonnegative.")
        out["uncertainties"] = SimArray(np.where(invalid, np.nan, err), unit)
    return out


def write_fields(
    result: _Map,
    path: _Path,
    *,
    fields: Sequence[str] | None = None,
    masks: _Map | None = None,
    uncertainties: _Map | None = None,
    sky: _Map | None = None,
    chunks: tuple[int, ...] | None = None,
) -> None:
    """Write aligned scalar or xyz vector fields in one new file.

    Parameters
    ----------
    result : mapping
        Co-registered arrays and shared axes and edges, or PPV geometry.
    path : path-like
        New HDF5 or FITS destination. Existing products must be preserved.
    fields : sequence of str, optional
        Select named scalar or three-component arrays for output.
    masks : mapping, optional
        Boolean invalidity masks by field.
    uncertainties : mapping, optional
        Per-element standard deviations in compatible units.
    sky : mapping, optional
        ICRS tangent point and angular scale for the first two spatial axes.
    chunks : tuple of int, optional
        Requested chunk lengths along the HDF5 grid dimensions.

    Returns
    -------
    None
        Writes a new file containing the selected arrays, units and common geometry.

    See Also
    --------
    read_fields : Reopen selected columns or a cropped region.

    Notes
    -----
    For a constant angular scale S in kpc per arcsecond, the tangent-plane offset in arcseconds
    is the physical displacement divided by S. This conversion assumes one scale over the map.

    Use .fits for regular image HDUs and .h5 for chunked arrays. Pass
    fields by name alongside shared axes and edges in bin order. PPVCube
    geometry is also accepted. A True mask denotes a missing cell or
    component. A separate mask accompanies NaN for missing values. If NaN
    would round valid integers, HDF5 retains the integers with their mask.
    FITS rejects integer labels that cannot be stored in float64. Uncertainties
    are standard deviations with the field's shape and compatible units.

    For an ICRS tangent plane specify sky with center (RA, Dec in degrees),
    angular_scale in physical kpc/arcsec and optional origin in kpc.
    The first two axes must be spatial. Physical coordinates are retained
    as alternate WCS A in sky FITS images. Vector components use distinct
    images and remain in their original xyz frame.

    Examples
    --------
    Use a writable temporary directory folder with no existing maps.h5.

    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import write_fields, read_fields
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
    >>> write_fields(grid, folder / "maps.h5", fields=["T"])
    >>> data = read_fields(folder / "maps.h5")
    >>> assert np.allclose(data["T"].in_units("K"), [[1, 3]])
    """
    grid = _layout(result, None)
    keys = _names(result.get("fields", (grid.field,)) if fields is None else fields)
    masks = result.get("masks", {}) if masks is None else masks
    uncertainties = result.get("uncertainties", {}) if uncertainties is None else uncertainties
    if (masks.keys() | uncertainties.keys()) - set(keys):
        raise ValueError("Masks and uncertainties must refer to selected fields.")
    for name in keys:
        _layout(result, name)
    columns = {k: _columns(result[k], grid.shape, masks.get(k), uncertainties.get(k)) for k in keys}
    source = sky if sky is not None else result.get("sky")
    geometry = _sky(grid, source) if source is not None else None
    grid = _Layout(keys[0], grid.axes, grid.edges)
    right = result.get("include_rightmost", (True,) * len(grid.axes))
    if len(right) != len(grid.axes) or not all(
        isinstance(i, (bool, np.bool_)) for i in (*right, result.get("periodic", False))
    ):
        raise ValueError("Supply Boolean grid boundary settings.")
    ext = Path(path).suffix.lower()
    if ext in (".fits", ".fit", ".fts"):
        if chunks is not None:
            raise ValueError("Chunks are only supported for HDF5.")
        _write_fits(result, path, grid, columns, geometry)
    elif ext in (".h5", ".hdf5", ".hdf"):
        _write_hdf(result, path, grid, columns, geometry, _chunk_size(chunks, grid.shape))
    else:
        raise ValueError("Choose a FITS or HDF5 extension.")


def _write_hdf(
    result: _Map, path: _Path, grid: _Layout, columns: _Map, sky: _Map | None, size: tuple[int, ...]
) -> None:
    import h5py

    with h5py.File(path, "x") as f:
        _write_layout(f, grid, result)
        f.attrs["product_fields"] = tuple(columns)
        if sky is not None:
            for key, value in sky.items():
                f.attrs["sky_" + key] = np.asarray(value)
        for key, column in columns.items():
            for role, data in column.items():
                name = key if role == "data" else f"_{role}/{key}"
                ds = f.create_dataset(name, data=np.asarray(data), chunks=(*size, *data.shape[len(size) :]))
                ds.attrs["units"] = _unit_text(_unit(data))
        f.attrs["complete"] = True


def _read_hdf(path: _Path, region: _Region | None, fields: Sequence[str] | None) -> dict[str, Any]:
    import h5py

    with h5py.File(path, "r") as f:
        grid = _read_layout(f, fields[0] if fields else None, allow_vector=True)
        keys = _names(tuple(f.attrs.get("product_fields", (grid.field,))) if fields is None else fields)
        slices = grid.region(region)
        out = _read(f, grid, slices)
        if "values" not in keys:
            del out["values"]
        out.update(fields=keys, masks={}, uncertainties={})
        if "sky_center" in f.attrs:
            out["sky"] = _sky(grid, {k: f.attrs["sky_" + k] for k in ("center", "origin", "angular_scale")})
        for key in keys:
            if key != grid.field:
                _read_layout(f, key, allow_vector=True)
                out[key] = _read_field(f, key, slices)
            for role in _ROLES[1:]:
                name = f"_{role}/{key}"
                if name in f:
                    ds = f[name]
                    if ds.shape != f[key].shape:
                        raise ValueError("Inconsistent field geometry.")
                    out[role][key] = ds[slices] if role == "masks" else SimArray(ds[slices], ds.attrs["units"])
        return out


def _fits_wcs(grid: _Layout, sky: _Map | None) -> list[str]:
    steps = grid.regular_steps()
    linear = _fits_axes(grid, steps, spectral=True)
    if sky is None:
        return linear
    cards = [_fits_card("RADESYS", "ICRS"), _fits_card("WCSNAME", "Sky"), _fits_card("WCSNAMEA", "Physical")]
    for i, (name, sign) in enumerate((("RA---TAN", -1), ("DEC--TAN", 1)), 1):
        edge = grid.edges[i - 1]
        step = steps[i - 1] * edge.units.ratio("kpc")
        pixel = 0.5 + (float(sky["origin"][i - 1]) - float(edge.in_units("kpc")[0])) / step
        cards.extend(
            (
                _fits_card(f"CTYPE{i}", name),
                _fits_card(f"CUNIT{i}", "deg"),
                _fits_card(f"CRPIX{i}", pixel),
                _fits_card(f"CRVAL{i}", float(sky["center"][i - 1])),
                _fits_card(f"CDELT{i}", float(sign * step / (3600 * float(sky["angular_scale"])))),
            )
        )
    cards.extend(card for card in linear if card[:8].strip()[-1] not in "12")
    for card in linear:
        key = card[:8].strip() + "A"
        cards.append(key.ljust(8) + card[8:])
    return cards


def _metadata(result: _Map, grid: _Layout) -> list[str]:
    right = result.get("include_rightmost", (True,) * len(grid.axes))
    cards = [
        _fits_card("PERIODIC", bool(result.get("periodic", False))),
        _fits_card("INCRIGHT", "".join(str(int(v)) for v in right)),
    ]
    for i, key in enumerate(_TAGS):
        if key in result:
            cards.append(_fits_card(f"PBTAG{i}", str(result[key])))
    for i, key in enumerate(_PPV_SCALARS):
        if key in result:
            x = result[key]
            _reject_masked(x)
            cards.extend((_fits_card(f"PBVAL{i}", float(x)), _fits_card(f"PBUNIT{i}", _unit_text(_unit(x)))))
    return cards


def _planes(columns: _Map, ndim: int) -> Iterator[tuple[str, str, str, Any]]:
    for name, fields in columns.items():
        for role in _ROLES:
            if role not in fields:
                continue
            a = fields[role]
            if a.ndim == ndim:
                yield name, role, "", a
            else:
                for i, suffix in enumerate("XYZ"):
                    yield name, role, suffix, a[..., i]


def _write_fits(result: _Map, path: _Path, grid: _Layout, columns: _Map, sky: _Map | None) -> None:
    common = _fits_wcs(grid, sky) + _metadata(result, grid)
    dims = [_fits_card("BITPIX", -64), _fits_card("NAXIS", len(grid.axes))]
    dims.extend(_fits_card(f"NAXIS{i}", n) for i, n in enumerate(grid.shape, 1))
    images = []
    for i, (name, role, part, data) in enumerate(_planes(columns, len(grid.axes))):
        _check_fits_precision(data)
        if i == 0:
            cards = [_fits_card("SIMPLE", True), *dims, _fits_card("EXTEND", True)]
        else:
            cards = [_fits_card("XTENSION", "IMAGE"), *dims, _fits_card("PCOUNT", 0), _fits_card("GCOUNT", 1)]
        label = f"{name}.{role}" + (f".{part}" if part else "")
        cards.extend(
            (
                _fits_card("EXTNAME", label),
                _fits_card("BTYPE", name),
                _fits_card("PBROLE", role),
                _fits_card("PBCOMP", part),
            )
        )
        unit = _unit(data)
        factor = unit.ratio("1") if unit.is_dimensionless() else float(unit)
        if not 0 < factor < np.inf:
            raise ValueError("FITS requires a positive, finite unit scale.")
        if not unit.is_dimensionless():
            cards.append(_fits_card("BUNIT", _fits_unit(unit)))
        images.append((cards + common, data, factor))
    images[0][0].append(_fits_card("NEXTEND", len(images) - 1))
    with open(path, "xb") as f:
        for cards, data, factor in images:
            _write_image(f, cards, data, factor)


def _decode_unit(text: str) -> Any:
    """Inverse of _fits_unit for physical terms emitted by this package."""
    terms = []
    for term in text.split():
        token = re.fullmatch(r"([A-Za-z_]+)(-?[0-9]+|\(-?[0-9]+/[0-9]+\))?", term)
        if token is None:
            raise ValueError("Unsupported FITS unit.")
        base, power = token.groups()
        base = "Msol" if base == "solMass" else base
        terms.append(base + ("^" + power.strip("()") if power else ""))
    return units.Unit(" ".join(terms) or "1")


def _header(f: Any) -> dict[str, str]:
    h: dict[str, str] = {}
    while True:
        block = f.read(2880)
        if len(block) != 2880:
            raise ValueError("Truncated FITS header.")
        for i in range(0, 2880, 80):
            card = block[i : i + 80].decode("ascii")
            key = card[:8].strip()
            if key == "END":
                return h
            if card[8:10] != "= " or key in h:
                raise ValueError("Expected single-value FITS image cards.")
            value = card[10:].strip()
            h[key] = value[1:-1].rstrip().replace("''", "'") if value.startswith("'") else value


def _image(f: Any, size: int, first: bool) -> tuple[dict[str, str], np.ndarray]:
    h = _header(f)
    if (h.get("SIMPLE") != "T" if first else h.get("XTENSION") != "IMAGE") or h.get("BITPIX") != "-64":
        raise ValueError("Expected a float64 image written by this package.")
    ndim = int(h["NAXIS"])
    if not 1 <= ndim <= 4 or any(k in h for k in ("BSCALE", "BZERO", "BLANK")):
        raise ValueError("Unsupported FITS image encoding.")
    shape = tuple(int(h[f"NAXIS{i}"]) for i in range(1, ndim + 1))
    n = math.prod(shape)
    extent = (n * 8 + 2879) // 2880 * 2880
    if min(shape) < 1 or extent > size - f.tell():
        raise ValueError("Invalid image shape or truncated FITS array.")
    a = np.fromfile(f, dtype=">f8", count=n).reshape(shape, order="F").astype(float)
    f.seek(extent - n * 8, 1)
    return h, a


def _fits_grid(h: dict[str, str], shape: tuple[int, ...]) -> tuple[_Layout, dict[str, Any]]:
    suffix = "A" if h["CTYPE1"] == "RA---TAN" else ""
    axes = []
    edges = []
    for i, n in enumerate(shape, 1):
        end = f"{i}{suffix}"
        if h["CTYPE" + end] not in ("LINEAR", "VELO"):
            raise ValueError("Unsupported physical coordinate.")
        first = float(h["CRVAL" + end])
        step = float(h["CDELT" + end])
        edges.append(
            SimArray(
                first + step * (np.arange(n + 1) + 0.5 - float(h["CRPIX" + end])),
                _decode_unit(h.get("CUNIT" + end, "")),
            )
        )
        axes.append(h["CNAME" + end])
    grid = _layout({"axes": axes, "edges": edges}, h["BTYPE"])
    meta: dict[str, Any] = {"periodic": h.get("PERIODIC") == "T"}
    if suffix:
        if h["CTYPE2"] != "DEC--TAN":
            raise ValueError("Expected a tangent plane.")
        origin = []
        scale = []
        for i in (1, 2):
            values = np.asarray(grid.edges[i - 1].in_units("kpc"))
            dx = values[1] - values[0]
            origin.append(values[0] + (float(h[f"CRPIX{i}"]) - 0.5) * dx)
            scale.append((-1 if i == 1 else 1) * dx / (3600 * float(h[f"CDELT{i}"])))
        if not np.isclose(scale[0], scale[1], rtol=1e-9, atol=0):
            raise ValueError("Inconsistent sky scales.")
        meta["sky"] = _sky(
            grid, {"center": (float(h["CRVAL1"]), float(h["CRVAL2"])), "angular_scale": scale[0], "origin": origin}
        )
    for j, key in enumerate(_TAGS):
        if f"PBTAG{j}" in h:
            meta[key] = h[f"PBTAG{j}"]
    for j, key in enumerate(_PPV_SCALARS):
        if f"PBVAL{j}" in h:
            meta[key] = SimArray(float(h[f"PBVAL{j}"]), h[f"PBUNIT{j}"])
    return grid, meta


def _combine(parts: dict[str, SimArray]) -> SimArray:
    if set(parts) == {""}:
        return parts[""]
    if set(parts) != set("XYZ") or len({str(a.units) for a in parts.values()}) != 1:
        raise ValueError("Expected consistent xyz components.")
    return SimArray(np.stack([np.asarray(parts[k]) for k in "XYZ"], axis=-1), parts["X"].units)


def _read_fits(path: _Path, region: _Region | None, fields: Sequence[str] | None) -> dict[str, Any]:
    planes: dict[str, dict[str, dict[str, SimArray]]] = {}
    count = 0
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        while f.tell() < size:
            h, data = _image(f, size, not planes)
            wcs = {
                k: v
                for k, v in h.items()
                if k.startswith(("C", "NAXIS", "PBVAL", "PBUNIT", "PBTAG", "PERIODIC", "INCRIGHT"))
            }
            if not planes:
                grid, out = _fits_grid(h, data.shape)
                expected = int(h.get("NEXTEND", "0")) + 1
                slices = grid.region(region)
                right = tuple(c == "1" for c in h.get("INCRIGHT", "1" * len(grid.axes)))
                reference = wcs
            elif wcs != reference:
                raise ValueError("Images must share the same grid.")
            key = h["BTYPE"]
            role = h.get("PBROLE", "data")
            part = h.get("PBCOMP", "")
            column = planes.setdefault(key, {}).setdefault(role, {})
            if role not in _ROLES or part in column:
                raise ValueError("Unknown or duplicate field component.")
            column[part] = SimArray(data[slices].copy(), _decode_unit(h.get("BUNIT", "")))
            count += 1
    if not planes:
        raise ValueError("Empty FITS file.")
    if count != expected:
        raise ValueError("Incomplete or unexpected FITS extensions.")
    keys = tuple(planes) if fields is None else tuple(fields)
    out.update(
        fields=keys,
        axes=grid.axes,
        periodic=out["periodic"] and slices == grid.region(None),
        masks={},
        uncertainties={},
    )
    out["edges"] = tuple(e[s.start : s.stop + 1] for e, s in zip(grid.edges, slices, strict=True))
    _coordinates(out, grid, slices, out["edges"], right)
    for key in keys:
        roles = planes[key]
        out[key] = _combine(roles["data"])
        for role in _ROLES[1:]:
            if role in roles:
                a = _combine(roles[role])
                if a.shape != out[key].shape:
                    raise ValueError("Inconsistent component shapes.")
                out[role][key] = np.asarray(a, dtype=bool) if role == "masks" else a
    return out


def read_fields(path: _Path, region: _Region | None = None, *, fields: Sequence[str] | None = None) -> dict[str, Any]:
    """Read products created by write_fields, write_ppv, write_product or write_fits.

    Parameters
    ----------
    path : str or Path
        Input product file.
    region : tuple of slices, optional
        Subvolume in axis order.
    fields : sequence of str, optional
        Field names to load.

    Returns
    -------
    dict
        Grid metadata and selected fields.

    See Also
    --------
    write_fields : Store several aligned observables.

    Notes
    -----
    All selected observables are cropped to the same cells. HDF5 fields with
    missing integer labels that require more than float64 precision return
    a MaskedArray with units on its underlying SimArray. Consult masks for
    the full per-field invalidity map.

    Select named fields or all fields. Supply a forward slice per grid
    axis to crop. HDF5 reads only requested data. FITS support is limited
    to the uncompressed image headers and data produced by this package.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbody.array import SimArray
    >>> grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
    >>> from pynbodyext.properties import write_product
    >>> path = folder / "t.h5"
    >>> write_product(grid, path, field="T")
    >>> from pynbodyext.properties import read_fields
    >>> assert read_fields(path)["T"].tolist() == [[1.0, 3.0]]
    """
    if fields is not None:
        fields = _names(fields)
    with open(path, "rb") as f:
        fits = f.read(6) == b"SIMPLE"
    try:
        return (_read_fits if fits else _read_hdf)(path, region, fields)
    except KeyError as exc:
        raise ValueError(f"Missing field or required metadata: {exc}") from exc
