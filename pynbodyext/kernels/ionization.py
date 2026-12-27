"""Validate equilibrium grids and interpolate selected channels together in bounded batches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import array_unit_context, increasing_edges, scaled_values

if TYPE_CHECKING:
    from collections.abc import Sequence

ELEMENTS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn".split()
_STAGES = "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI XXII XXIII XXIV XXV XXVI XXVII XXVIII XXIX XXX XXXI".split()
_IONS = {
    e + suffix: (e, i) for number, e in enumerate(ELEMENTS, start=1) for i, suffix in enumerate(_STAGES[: number + 1])
}
SPECIAL = {"cooling", "heating", "electron_abundance"}
HYDROGEN = ("HI", "HII", "H2")
COORDINATES = {"T": "K", "nH": "cm^-3", "Z": "1", "z": "1"}


def ion_stage(name: str) -> tuple[str, int]:
    """Resolve spectroscopic notation to element and zero-based charge."""
    if name not in _IONS:
        raise ValueError(f"Unknown ion {name!r}. Use a valid element and ion stage such as OVI.")
    return _IONS[name]


def _numeric(values: Any, name: str, target: str | None = None) -> np.ndarray:
    context: dict[str, float] = {}
    source = array_unit_context(values, context)
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or np.ma.is_masked(values):
        raise ValueError(f"{name} must contain real unmasked values.")
    array = np.asarray(raw, dtype=float)
    if units.has_unit(source):
        if target is None:
            raise ValueError(f"Supply {name} numerically in the declared table convention.")
        array = scaled_values(array, source.units.ratio(target, **context))
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite.")
    return array


def check_channels(fields: tuple[str, ...]) -> None:
    if not fields or any(not isinstance(k, str) for k in fields) or len(set(fields)) != len(fields):
        raise ValueError("Select distinct equilibrium fields.")
    for name in fields:
        if name not in SPECIAL and name != "H2":
            ion_stage(name)
    if "H2" in fields and not set(HYDROGEN) <= set(fields):
        raise ValueError("A molecular table must include HI, HII and H2 together.")


def axis_grid(axes: dict[str, Any], extra_units: dict[str, str]) -> tuple[tuple[str, np.ndarray], ...]:
    """Keep dimension order explicit even when mappings are sorted in a recipe."""
    names = [key.removeprefix("log_") for key in axes]
    if not names or "T" not in names or len(set(names)) != len(names):
        raise ValueError("Expected a T or log_T axis and distinct physical coordinates.")
    if set(extra_units) != set(names) - COORDINATES.keys():
        raise ValueError("Specify extra_units for every additional axis and no other coordinates.")
    for name, unit in extra_units.items():
        if (
            not name.isidentifier()
            or name in {"table", "bounds", "batch_size"}
            or not isinstance(unit, str)
            or not unit.strip()
        ):
            raise ValueError("Supply a valid extra coordinate name and unit.")
        units.Unit(unit)
    result = []
    for key, name in zip(axes, names, strict=True):
        axis = _numeric(axes[key], key)
        if axis.ndim != 1 or not axis.size:
            raise ValueError(f"{key} must be a nonempty one-dimensional grid.")
        axis = increasing_edges(axis, key).copy()
        if key == name and ((name in ("T", "nH") and axis[0] <= 0) or (name in ("z", "Z") and axis[0] < 0)):
            raise ValueError(f"Nonphysical {name} axis.")
        axis.flags.writeable = False
        result.append((key, axis))
    return tuple(result)


def _fraction(name: str) -> bool:
    return name not in SPECIAL and not name.startswith("_")


def pack_channels(
    shape: tuple[int, ...], values: dict[str, Any], logarithmic: tuple[str, ...], *, published: bool = False
) -> np.ndarray:
    if len(set(logarithmic)) != len(logarithmic) or set(logarithmic) - values.keys():
        raise ValueError("log_fields must be a unique subset of the supplied channels.")
    result = np.empty((*shape, len(values)))
    for j, (key, column) in enumerate(values.items()):
        raw = _numeric(column, key)
        if raw.shape != shape:
            raise ValueError(f"{key} must have grid shape {shape}.")
        if key in logarithmic:
            if np.any(raw >= np.log10(np.finfo(float).max)):
                raise ValueError(f"{key} exceeds the physical floating-point range.")
        elif np.any(raw < 0):
            raise ValueError(f"{key} cannot be negative.")
        if _fraction(key) and np.any(raw > (0 if key in logarithmic else 1)):
            raise ValueError(f"{key} fraction exceeds unity.")
        result[..., j] = raw
    species: dict[str, list[int]] = {}
    for j, key in enumerate(values):
        if _fraction(key):
            element = "H" if key == "H2" else ion_stage(key)[0]
            species.setdefault(element, []).append(j)
    # Published grids are rounded and may omit rare hydrogen-bearing ions.
    tolerance = 0.02 if published else 5e-7
    for element, indices in species.items():
        if len(indices) == 1:
            continue
        total = np.zeros(shape)
        for j in indices:
            col = result[..., j]
            total += 10**col if tuple(values)[j] in logarithmic else col
        if element == "H" and np.any(np.abs(total - 1) > tolerance):
            raise ValueError("Hydrogen fractions must close the hydrogen budget at grid nodes.")
        if np.any(total > 1 + tolerance):
            raise ValueError(f"Selected ion fractions exceed the {element} budget at grid nodes.")
    result.flags.writeable = False
    return result


def encode_fractions(
    values: np.ndarray, names: tuple[str, ...], logarithmic: tuple[str, ...], scale: float | None
) -> np.ndarray:
    """Optionally interpolate asinh(f / scale) without changing the source knots."""
    if scale is None:
        return values
    encoded = values.copy()
    for j, key in enumerate(names):
        if _fraction(key):
            channel = encoded[..., j]
            if key in logarithmic:
                np.power(10.0, channel, out=channel)
            channel /= scale
            np.arcsinh(channel, out=channel)
    encoded.flags.writeable = False
    return encoded


def _axis_coordinate(key: str, grid: np.ndarray, x: np.ndarray, primordial: bool) -> tuple[np.ndarray, np.ndarray]:
    name = key.removeprefix("log_")
    if name in ("T", "nH") and np.any(x <= 0):
        raise ValueError(f"{name} must be positive.")
    if name in ("Z", "z") and np.any(x < 0):
        raise ValueError(f"{name} must be nonnegative.")
    if key != name:
        if np.any(x < 0):
            raise ValueError(f"{name} cannot be negative on a logarithmic coordinate.")
        with np.errstate(divide="ignore"):
            x = np.log10(x)
    lower = grid[0]
    if primordial and key == "log_Z":
        # Never interpolate across the gap from metal-free to the first enriched model.
        lower = np.where(np.isneginf(x), grid[0], grid[1])
        x = np.where(np.isneginf(x), grid[0], x)
    # Allow roundoff from unit conversions and z = 1/a - 1 at endpoints.
    # In particular a z=0 plane can have zero width. Keep the tolerance
    # relative for physical densities, which can be many decades below one.
    tol = 4 * np.finfo(float).eps
    floor = 1.0 if key != name or name == "z" else 0.0
    inside = (x >= lower - tol * np.maximum(floor, np.abs(lower))) & (x <= grid[-1] + tol * max(floor, abs(grid[-1])))
    return np.clip(x, lower, grid[-1]), inside


def _interpolate_batches(
    axes: tuple[tuple[str, np.ndarray], ...],
    values: np.ndarray,
    arrays: Sequence[np.ndarray],
    names: tuple[str, ...],
    logarithmic: tuple[str, ...],
    asinh_scale: float | None,
    batch_size: int,
) -> np.ndarray:
    """Skip constant dimensions once the full domain and output shape have been checked."""
    fractions = [i for i, k in enumerate(names) if _fraction(k)]
    softened = fractions if asinh_scale is not None else []
    logs = [i for i, k in enumerate(names) if k in logarithmic and i not in softened]
    hydrogen = [i for i, k in enumerate(names) if k in HYDROGEN]
    hydrogen_logs = [i for i in hydrogen if len(hydrogen) > 1 and i in logs]
    linear_positions = [j for j, i in enumerate(hydrogen) if i not in logs]

    def decode(block: np.ndarray) -> np.ndarray:
        if hydrogen_logs:
            # Joint closure needs ratios only. If any population risks
            # underflow, subtract the largest log before exponentiating.
            # Linear components (e.g. H2) may be exactly zero.
            tiny = np.minimum.reduce([block[:, i] for i in hydrogen_logs]) < np.log10(np.finfo(float).tiny)
            if tiny.any():
                selection = np.ix_(tiny, hydrogen)
                group = block[selection]
                with np.errstate(divide="ignore"):
                    group[:, linear_positions] = np.log10(group[:, linear_positions])
                group -= group.max(axis=1, keepdims=True)
                group[:, linear_positions] = 10 ** group[:, linear_positions]
                block[selection] = group
        if logs:
            block[:, logs] = 10 ** block[:, logs]
        if asinh_scale is not None:
            block[:, softened] = asinh_scale * np.sinh(block[:, softened])
        # Convex weights and inverse transforms may exceed unity by a few
        # ulps on a plateau. Neither electrons nor rates are fractions.
        for i in fractions:
            np.minimum(block[:, i], 1, out=block[:, i])
        return block

    fixed = tuple(i for i, (_, grid) in enumerate(axes) if len(grid) == 1)
    result = np.empty((arrays[0].size, values.shape[-1]))
    if len(fixed) == len(axes):
        result[:] = decode(values.reshape(1, -1).copy())
        return result

    from scipy.interpolate import RegularGridInterpolator

    grids = tuple(grid for _, grid in axes if len(grid) > 1)
    active = [x for i, x in enumerate(arrays) if i not in fixed]
    interpolate = RegularGridInterpolator(grids, np.squeeze(values, axis=fixed), bounds_error=True)
    for start in range(0, len(result), batch_size):
        stop = min(start + batch_size, len(result))
        points = np.column_stack([x.flat[start:stop] for x in active])
        result[start:stop] = decode(interpolate(points))
    return result


def sample_grid(
    axes: tuple[tuple[str, np.ndarray], ...],
    values: np.ndarray,
    names: tuple[str, ...],
    logarithmic: tuple[str, ...],
    extra_units: dict[str, str],
    inputs: dict[str, Any],
    *,
    primordial: bool,
    asinh_scale: float | None,
    bounds: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Evaluate a regular grid with a shared search and weights for all output channels."""
    check_integer(batch_size, "batch_size")
    if bounds not in ("raise", "clip", "nan"):
        raise ValueError("bounds must be 'raise', 'clip' or 'nan'.")
    required = {k.removeprefix("log_") for k, _ in axes}
    if inputs.keys() != required:
        raise ValueError(f"Expected coordinates {sorted(required)}, received {sorted(inputs)}.")
    coordinates, masks = [], []
    conventions = COORDINATES | extra_units
    for key, grid in axes:
        name = key.removeprefix("log_")
        x = _numeric(inputs[name], name, conventions[name])
        clipped, inside = _axis_coordinate(key, grid, x, primordial)
        if bounds == "raise" and not inside.all():
            raise ValueError(f"{name} outside the tabulated {key} range [{grid[0]}, {grid[-1]}].")
        coordinates.append(clipped)
        masks.append(inside)

    arrays = np.broadcast_arrays(*coordinates)
    shape = arrays[0].shape
    valid = np.ones(shape, dtype=bool)
    for mask in masks:
        valid &= mask
    result = _interpolate_batches(axes, values, arrays, names, logarithmic, asinh_scale, batch_size)

    output = {k: result[:, j].reshape(shape) for j, k in enumerate(names)}
    if "_failed" in output:
        failed = output.pop("_failed") > 0
        if failed.any() and bounds != "nan":
            raise ValueError("An interpolation stencil uses a failed grid point.")
        valid &= ~failed
    if "HI" in output and "HII" in output:
        group = [output[k] for k in HYDROGEN if k in output]
        total = np.sum(group, axis=0)
        if np.any(total <= 0):
            raise ValueError("Interpolated hydrogen group has zero population.")
        for fraction in group:
            np.divide(fraction, total, out=fraction)
    for rate in ("cooling", "heating"):
        if "_" + rate in output:
            output[rate] += output.pop("_" + rate)
    if bounds == "nan":
        result[~valid.ravel()] = np.nan
    output["valid"] = valid
    return output
