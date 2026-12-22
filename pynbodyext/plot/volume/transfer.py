"""Unit-aware visual emission and absorption on ordered Cartesian ray segments."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from matplotlib.colors import to_rgb
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import lengths_in_kpc

__all__ = ["TransferFunction"]

_Value = str | float
_Color = str | Sequence[float]
_RGB = tuple[float, float, float]


def _field_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply a nonempty field name.")
    return value


def _quantity(value: _Value, name: str, *, positive: bool = False) -> _Value:
    if isinstance(value, str) and value.strip():
        try:
            number = float(units.Unit(value))
        except (KeyError, ValueError, units.UnitsException) as exc:
            raise ValueError(f"Invalid {name} quantity {value!r}.") from exc
    elif isinstance(value, (float, int, np.floating, np.integer)) and not isinstance(value, bool):
        number = value = float(value)
    else:
        raise ValueError(f"Supply a scalar or a quantity string for {name}.")
    if not np.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"Invalid {name} value {value!r}.")
    return value


def _convert(value: _Value, field: SimArray, name: str, *, positive: bool = False) -> float:
    if isinstance(value, str):
        try:
            value = float(units.Unit(value).ratio(field.units if units.has_unit(field) else "1"))
        except (units.UnitsException, ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"Cannot convert {value!r} to the units of {name!r}.") from exc
    if not np.isfinite(value) or (positive and value <= 0):
        requirement = "finite and positive" if positive else "finite"
        raise ValueError(f"Converted quantity for {name!r} must be {requirement}.")
    return value


def _color(color: _Color) -> _RGB:
    if (isinstance(color, str) and color.lower() == "none") or (not isinstance(color, str) and len(color) != 3):
        raise ValueError("Supply a color name or three RGB components.")
    try:
        rgb = to_rgb(color if isinstance(color, str) else (color[0], color[1], color[2]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid color {color!r}.") from exc
    if not np.isfinite(rgb).all():
        raise ValueError("Supply a finite color.")
    return rgb


@dataclass(frozen=True)
class _Layer:
    color: _RGB | None
    strength: float
    weight: str | None
    reference: _Value | None
    field: str | None = None
    center: _Value = 0
    sigma: _Value = 0
    bounds: tuple[_Value, _Value] | None = None
    log: bool = False

    def __post_init__(self) -> None:
        if self.weight is not None:
            _field_name(self.weight)
        if not isinstance(self.log, bool):
            raise ValueError("Supply a Boolean log flag.")
        if (
            not isinstance(self.strength, (float, int, np.floating, np.integer))
            or isinstance(self.strength, bool)
            or not np.isfinite(self.strength)
            or self.strength < 0
        ):
            raise ValueError("Supply a finite nonnegative strength per kpc.")
        if (self.weight is None) != (self.reference is None):
            raise ValueError("Supply both a weight field and its reference.")
        if self.reference is not None:
            _quantity(self.reference, "reference", positive=True)

    def evaluate(self, fields: Mapping[str, SimArray], valid: np.ndarray) -> np.ndarray:
        """Build one per-kpc coefficient and intersect the shared coverage mask."""
        coefficient = np.full(len(valid), self.strength, dtype=float)
        if self.weight is not None and self.reference is not None:
            field = fields[self.weight]
            weight = np.asarray(field, dtype=float)
            finite = np.isfinite(weight)
            if np.any(finite & (weight < 0)):
                raise ValueError(f"Negative weights in {self.weight!r}.")
            valid &= finite
            scale = np.where(finite, weight, 0.0) / _convert(self.reference, field, self.weight, positive=True)
            if self.color is None and self.log:
                scale = np.log1p(scale) / np.log(2.0)
            coefficient *= scale
        if self.field is None:
            return coefficient

        field = fields[self.field]
        x = np.asarray(field, dtype=float)
        # No velocity or temperature measurement is needed for a zero-mass cell.
        finite = np.isfinite(x)
        valid &= finite | (coefficient == 0)
        x = np.where(finite, x, 0.0)
        if self.bounds is not None:
            lo, hi = (_convert(v, field, self.field) for v in self.bounds)
            if lo >= hi:
                raise ValueError("The lower bound must be smaller than the upper bound.")
            return coefficient * ((x >= lo) & (x < hi))
        center = _convert(self.center, field, self.field, positive=self.log)
        sigma = _convert(self.sigma, field, self.field, positive=True)
        with np.errstate(over="ignore"):
            if self.log:
                delta = np.log10(x, out=np.full_like(x, -np.inf), where=x > 0) - np.log10(center)
            else:
                delta = x - center
            return coefficient * np.exp(-0.5 * (delta / sigma) ** 2)


def _volume_kernel(name: str) -> Callable[..., Any] | None:
    """Retain NumPy rendering with older wheels or an unavailable extension."""
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    return getattr(_native, name, None)


def _composite(
    emission: np.ndarray, opacity: np.ndarray, lengths: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine adjacent slabs in a balanced tree, never across independent rays."""
    kernel = _volume_kernel("volume_composite")
    if kernel is not None:
        result = kernel(emission, opacity, lengths, offsets)
        if result is not None:
            rgb, trans, valid_length = result
            return rgb, trans, valid_length
    counts = np.diff(offsets)
    occupied = counts > 0
    rgb = np.zeros((len(counts), 3))
    trans = np.ones(len(counts))
    valid_length = np.zeros(len(counts))
    if not len(lengths):
        return rgb, trans, valid_length

    starts = offsets[:-1][occupied]
    valid_length[occupied] = np.add.reduceat(lengths, starts)
    tau = opacity * lengths
    factor = np.divide(-np.expm1(-tau), tau, out=np.ones_like(tau), where=tau > 0)
    emission *= (lengths * factor)[:, None]

    # Each pair has E = E_near + exp(-tau_near) E_far. A global prefix sum
    # followed by subtraction would lose faint rays after an opaque one.
    rows = np.arange(len(lengths))
    local = rows - np.repeat(offsets[:-1], counts)
    while local.any():
        odd = local % 2 == 1
        far = rows[odd]
        near = rows[np.flatnonzero(odd) - 1]
        emission[near] += np.exp(-tau[near, None]) * emission[far]
        tau[near] += tau[far]
        rows = rows[~odd]
        local = local[~odd] // 2

    rgb[occupied] = emission[starts]
    trans[occupied] = np.exp(-tau[starts])
    return rgb, trans, valid_length


@dataclass(frozen=True)
class TransferFunction:
    """An immutable sum of visual emission layers and grey absorption.

    Each builder returns a new transfer function. Supply field thresholds as
    numbers in the input units or as pynbody quantities such as "100 km s^-1".
    Colors are Matplotlib names or RGB triples in [0, 1]. Emission strengths are
    linear RGB per kpc. Supply both weight_field and a positive reference to
    multiply the emission by their ratio. These are illustrative coefficients.

    Examples
    --------
    >>> tf = TransferFunction().gaussian("temp", center="1e6 K", sigma=0.3, log=True, color="orange")
    >>> tf = tf.opacity("rho", reference="1e7 Msol kpc^-3", strength=0.5)
    >>> tf.fields
    ('temp', 'rho')
    """

    _layers: tuple[_Layer, ...] = ()

    @property
    def fields(self) -> tuple[str, ...]:
        """Return the required scalar field names in order of first use."""
        return tuple(dict.fromkeys(n for layer in self._layers for n in (layer.field, layer.weight) if n is not None))

    def _add(self, layer: _Layer) -> Self:
        return type(self)((*self._layers, layer))

    def constant(
        self, *, color: _Color, strength: float = 1.0, weight_field: str | None = None, reference: _Value | None = None
    ) -> Self:
        """Add constant emission, optionally scaled by weight_field / reference."""
        return self._add(_Layer(_color(color), strength, weight_field, reference))

    def gaussian(
        self,
        field: str,
        *,
        center: _Value,
        sigma: _Value,
        color: _Color,
        strength: float = 1.0,
        weight_field: str | None = None,
        reference: _Value | None = None,
        log: bool = False,
    ) -> Self:
        """Add a unit-peak Gaussian. With log=True, center is positive and sigma is in dex.

        A nonpositive field has zero response in log mode.
        """
        if log and isinstance(sigma, str):
            raise ValueError("Supply log sigma as a number in dex.")
        center = _quantity(center, "center", positive=log)
        sigma = _quantity(sigma, "sigma", positive=True)
        return self._add(
            _Layer(_color(color), strength, weight_field, reference, _field_name(field), center, sigma, log=log)
        )

    def tophat(
        self,
        field: str,
        *,
        lower: _Value,
        upper: _Value,
        color: _Color,
        strength: float = 1.0,
        weight_field: str | None = None,
        reference: _Value | None = None,
    ) -> Self:
        """Add emission where lower <= field < upper, with bounds in physical units."""
        bounds = (_quantity(lower, "lower"), _quantity(upper, "upper"))
        return self._add(_Layer(_color(color), strength, weight_field, reference, _field_name(field), bounds=bounds))

    def opacity(self, field: str, *, reference: _Value, strength: float = 1.0, log: bool = False) -> Self:
        """Add inverse-kpc absorption proportional to x = field / reference.

        With log=True the response is log2(1+x). Both choices give zero
        absorption in vacuum and strength per kpc at the reference.
        """
        return self._add(_Layer(None, strength, _field_name(field), reference, log=log))

    def compose(
        self, fields: Mapping[str, SimArray], lengths: np.ndarray, offsets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate flat, near-to-far segments with piecewise constant coefficients.

        Supply one sample per field and segment, positive lengths (bare kpc) and
        integer ray offsets starting at 0 and ending at the segment count.
        Equal adjacent offsets specify an empty ray. Missing fields raise
        KeyError. A masked or nonfinite field leaves the segment transparent and removes
        it from valid length, except for window values at zero emission weight.

        Return unclipped linear RGB of shape (rays, 3), grey transmittance and
        valid length in kpc. Empty rays return black, one and zero respectively.
        """
        rgb, transmittance, valid, _ = self._integrate(fields, lengths, offsets)
        return rgb, transmittance, valid

    def _integrate(
        self, fields: Mapping[str, SimArray], lengths: np.ndarray, offsets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Retain the per-segment opacity for unresolved foreground attenuation."""
        if np.ma.isMaskedArray(lengths) or np.ma.isMaskedArray(offsets):
            raise ValueError("Supply unmasked lengths and offsets.")
        try:
            lengths = lengths_in_kpc(lengths)
        except units.UnitsException as exc:
            raise ValueError("Supply lengths convertible to kpc.") from exc
        offsets = np.asarray(offsets)
        if lengths.ndim != 1 or not np.all(np.isfinite(lengths) & (lengths > 0)):
            raise ValueError("Supply finite positive segment lengths in kpc.")
        if (
            offsets.ndim != 1
            or offsets.dtype.kind not in "iu"
            or not offsets.size
            or offsets[0] != 0
            or offsets[-1] != lengths.size
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError("Supply nondecreasing integer offsets from zero through the segment count.")
        samples = {}
        for name in self.fields:
            field = fields[name]
            if field.shape != lengths.shape or field.dtype.kind not in "iuf":
                raise ValueError(f"Supply one real value per segment for {name!r}.")
            if np.ma.isMaskedArray(field):
                source = field if units.has_unit(field) else field.data
                values = np.where(np.ma.getmaskarray(field), np.nan, np.asarray(field))
                field = SimArray(values, source.units if units.has_unit(source) else "1", copy=False)
            samples[name] = field
        valid = np.ones(len(lengths), dtype=bool)
        emission = np.zeros((len(lengths), 3))
        opacity = np.zeros_like(lengths)
        try:
            with np.errstate(over="raise", invalid="raise"):
                for layer in self._layers:
                    coefficient = layer.evaluate(samples, valid)
                    if layer.color is None:
                        opacity += coefficient
                    else:
                        emission += coefficient[:, None] * layer.color
                if not np.isfinite(emission).all() or not np.isfinite(opacity).all():
                    raise ValueError("Emission and opacity must remain finite.")
                emission[~valid] = 0
                opacity[~valid] = 0
                result = _composite(
                    emission, opacity, np.where(valid, lengths, 0.0), offsets.astype(np.intp, copy=False)
                )
                return *result, opacity
        except FloatingPointError as exc:
            raise ValueError("Emission and opacity integrals must remain finite.") from exc
