"""Read selected channels from published equilibrium tables without importing particle providers."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from pynbodyext.kernels.ionization import ELEMENTS, HYDROGEN, axis_grid, encode_fractions, ion_stage, pack_channels

_PS_ELEMENTS = dict(
    zip(
        "H He C N O Ne Mg Si S Ca Fe".split(),
        (
            "00hydrogen",
            "01helium",
            "02carbon",
            "03nitrogen",
            "04oxygen",
            "05neon",
            "06magnesium",
            "07silicon",
            "08sulphur",
            "09calcium",
            "10iron",
        ),
        strict=True,
    )
)


def _dataset(handle: Any, key: str) -> Any:
    """Bind every data source, including bins and masks, to the same content digest."""
    import h5py

    block = handle[key]
    if not isinstance(block, h5py.Dataset) or block.is_virtual or block.external or block.file != handle:
        raise ValueError(f"{key} must be a dataset stored inside the pinned file.")
    return block


def _planes(z: np.ndarray, redshift: float | None) -> slice:
    if redshift is None:
        return slice(None)
    if not z[0] <= redshift <= z[-1]:
        raise ValueError("Selected redshift is outside the published table.")
    i = int(np.searchsorted(z, redshift))
    if z[i] == redshift:
        return slice(i, i + 1)
    return slice(i - 1, i + 1)


def _hummels(handle: Any, fields: tuple[str, ...], redshift: float | None) -> tuple[dict, dict]:
    data: dict[str, np.ndarray] = {}
    grid: dict[str, np.ndarray] = {}
    for name in fields:
        element, charge = ion_stage(name)
        block = _dataset(handle, element)
        axes = dict(
            zip(
                ("log_nH", "z", "log_T"),
                (np.asarray(block.attrs[key]) for key in ("Parameter1", "Parameter2", "Temperature")),
                strict=True,
            )
        )
        if grid and any(not np.array_equal(grid[k], axis) for k, axis in axes.items()):
            raise ValueError("Ion tables must share the same physical axes.")
        if not grid:
            grid = dict(axis_grid(axes, {}))
        if block.shape != (ELEMENTS.index(element) + 2, *(len(a) for a in axes.values())):
            raise ValueError(f"Invalid {element} stage count or density, redshift, temperature grid.")
        data[name] = block[charge, :, _planes(axes["z"], redshift), :]
    grid["z"] = grid["z"][_planes(grid["z"], redshift)]
    return grid, data


def _ploeckinger(handle: Any, fields: tuple[str, ...], redshift: float | None) -> tuple[dict, dict]:
    axes = {
        key: _dataset(handle, f"TableBins/{dataset}Bins")[()]
        for key, dataset in (
            ("z", "Redshift"),
            ("log_T", "Temperature"),
            ("log_Z", "Metallicity"),
            ("log_nH", "Density"),
        )
    }
    axes = dict(axis_grid(axes, {}))
    if len(axes["log_Z"]) < 2 or axes["log_Z"][0] > -10:
        raise ValueError("Expected a distinct primordial metallicity bin.")
    shape = tuple(len(a) for a in axes.values())
    plane = _planes(axes["z"], redshift)
    axes["z"] = axes["z"][plane]

    def read(key: str, index: int, count: int) -> np.ndarray:
        dataset = _dataset(handle, "Tdep/" + key)
        if dataset.shape != (*shape, count):
            raise ValueError(f"Invalid {key} axes or channel count.")
        return dataset[plane, ..., index]

    data: dict[str, np.ndarray] = {}
    for name in fields:
        if name in HYDROGEN:
            data[name] = read("HydrogenFractionsVol", HYDROGEN.index(name), 3)
        elif name == "electron_abundance":
            data[name] = read("ElectronFractions", -1, 14)
        elif name in ("cooling", "heating"):
            key = name.title()
            labels = [s.decode().strip() for s in _dataset(handle, "Identifier" + key)[:]]
            # These totals include the individual channels. Interpolate
            # their logarithms separately and sum in linear space.
            for prefix, label in (("", "TotalPrim"), ("_", "TotalMetal")):
                if labels.count(label) != 1:
                    raise ValueError(f"Expected one {label} channel in {key}.")
                data[prefix + name] = read(key, labels.index(label), len(labels))
        else:
            element, charge = ion_stage(name)
            data[name] = read("IonFractions/" + _PS_ELEMENTS[element], charge, ELEMENTS.index(element) + 2)
    failures = _dataset(handle, "Tdep/GridFails")
    if failures.shape != shape:
        raise ValueError("Invalid failure mask shape.")
    failed = failures[plane] != 0
    if failed.any():
        # Keep bad values out of neighboring, zero-weight stencils. Positive
        # weights on these rows are checked by the interpolated failure flag.
        for key, column in data.items():
            column[failed] = 0 if key == "HI" else -50
        data["_failed"] = failed.astype(float)
    return axes, data


def _stamp(path: Path) -> tuple[int, ...]:
    status = path.stat()
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


@lru_cache(maxsize=8)
def _digest(path: Path, stamp: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        result = hashlib.file_digest(stream, "sha256").hexdigest()
    if _stamp(path) != stamp:
        raise ValueError("The table changed while hashing it.")
    return result


def file_digest(path: Path) -> str:
    return _digest(path, _stamp(path))


@lru_cache(maxsize=2)
def _read(
    path: Path,
    digest: str,
    format: str,
    fields: tuple[str, ...],
    redshift: float | None,
    custom: tuple,
    scale: float | None,
) -> tuple:
    import h5py

    extra: dict[str, str] = {}
    try:
        with h5py.File(path, "r") as handle:
            if format == "custom":
                axes, units, datasets, logarithmic = custom
                grid, extra = dict(axes), dict(units)
                data = {}
                for name, key in zip(fields, datasets, strict=True):
                    data[name] = _dataset(handle, key)[()]
            else:
                reader = {"hummels17": _hummels, "ps20": _ploeckinger}[format]
                grid, data = reader(handle, fields, redshift)
                logarithmic = tuple(k for k in data if k != "_failed")
    except KeyError as err:
        raise ValueError(f"Missing table field or axis in {format}: {err}") from err
    if file_digest(path) != digest:
        raise ValueError("Table digest changed during the read.")
    axes = axis_grid(grid, extra)
    channels = pack_channels(tuple(len(knots) for _, knots in axes), data, logarithmic, published=format != "custom")
    return axes, encode_fractions(channels, tuple(data), logarithmic, scale), tuple(data), logarithmic


def file_grid(recipe: Any) -> tuple:
    """Check the active path even on a hit. Never retain open file handles."""
    path = Path(recipe["path"])
    if file_digest(path) != recipe["sha256"]:
        raise ValueError("The table digest changed. Load a new recipe for the replacement file.")
    fields = tuple(recipe["fields"])
    custom: tuple = ()
    if recipe["format"] == "custom":
        custom = (
            tuple((k, tuple(v)) for k, v in recipe["axes"]),
            tuple(recipe["extra_units"].items()),
            tuple(recipe["datasets"]),
            tuple(recipe["log_fields"]),
        )
    elif any(k in HYDROGEN for k in fields):
        # A log interpolation does not preserve sums. Use the same full
        # group even for single-channel requests and project it afterwards.
        group = HYDROGEN if recipe["format"] == "ps20" else HYDROGEN[:2]
        fields = (*group, *(name for name in fields if name not in group))
    grid = _read(
        path, recipe["sha256"], recipe["format"], fields, recipe.get("redshift"), custom, recipe["asinh_scale"]
    )
    if "axes" in recipe and (
        len(recipe["axes"]) != len(grid[0])
        or any(
            key != name or not np.array_equal(a, b) for (key, a), (name, b) in zip(recipe["axes"], grid[0], strict=True)
        )
    ):
        raise ValueError("The table axes differ from the selected file.")
    return grid
