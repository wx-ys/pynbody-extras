"""Unit-aware gas emission, grey absorption and stellar extinction on ordered rays."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, ClassVar, NamedTuple, Self

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units
from pynbodyext.util.deps import _native_symbol as _volume_kernel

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


def _bound_ratio(value: str, target: Any) -> float:
    """Convert a window edge in one operation for integral subunit ratios."""
    quantity = units.Unit(value)
    magnitude = float(quantity)
    # A pynbody quantity has an optional leading scalar. Retain its units
    # separately so conversion cannot round both the scale and the endpoint.
    source = quantity if magnitude == 1 else units.Unit(" ".join(value.split()[1:]) or "1")
    # Let pynbody verify dimensions before comparing the irreducible scales.
    # The ordinary ratio multiplies by a rounded reciprocal. Direct division
    # recovers integral ratios even for compound units such as pc^2 / kpc^2.
    converted = float(quantity.ratio(target))
    a, b = float(source.irrep()), float(units.Unit(target).irrep())
    if 0 < a < np.inf and 0 < b < np.inf:
        smaller, larger = sorted((a, b))
        count = larger / smaller
        if count <= 2**53 and count.is_integer() and count * smaller == larger:
            return magnitude / count if a < b else magnitude * count
    return converted


def _convert(value: _Value, field: SimArray, name: str, *, positive: bool = False, boundary: bool = False) -> float:
    if isinstance(value, str):
        try:
            target = field.units if units.has_unit(field) else "1"
            value = _bound_ratio(value, target) if boundary else float(units.Unit(value).ratio(target))
        except (units.UnitsException, ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"Cannot convert {value!r} to the units of {name!r}.") from exc
    if not np.isfinite(value) or (positive and value <= 0):
        requirement = "finite and positive" if positive else "finite"
        raise ValueError(f"Converted quantity for {name!r} must be {requirement}.")
    return value


def _channel(value: object) -> float:
    if not isinstance(value, Real):
        raise ValueError("Supply real RGB color components.")
    component = float(value)
    if not 0 <= component <= 1:
        raise ValueError("Supply three finite RGB color components in [0, 1].")
    return component


def _color(color: _Color) -> _RGB:
    """Resolve colour names on request. Stored RGB values need no plotting backend."""
    if isinstance(color, str):
        from pynbodyext.imaging._display import named_color

        if color.lower() == "none":
            raise ValueError("Supply a color name or three RGB components.")
        try:
            return named_color(color)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid color {color!r}.") from exc
    try:
        red, green, blue = color
        return _channel(red), _channel(green), _channel(blue)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Supply a color name or three RGB components.") from exc


def _dust_values(data: SimArray, target: str, name: str) -> np.ndarray:
    """Convert before multiplying so even float32 densities can be used in cgs."""
    source = data.data if np.ma.isMaskedArray(data) and not units.has_unit(data) else data
    if np.asarray(data).dtype.kind not in "iuf":
        raise ValueError(f"Expected real values for {name!r}.")
    scale = 1.0
    if units.has_unit(source):
        context = source.conversion_context() if hasattr(source, "conversion_context") else {}
        try:
            scale = float(source.units.ratio(target, **context))
        except (units.UnitsException, ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"Expected units convertible to {target} for {name!r}.") from exc
    elif target != "1":
        raise ValueError(f"Supply physical units convertible to {target} for {name!r}.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid unit scale for {name!r}.")
    values = np.asarray(data, dtype=float)
    if np.ma.isMaskedArray(data):
        values = np.where(np.ma.getmaskarray(data), np.nan, values)
    return values * scale


@dataclass(frozen=True)
class _DustLayer:
    """Mass extinction coefficients in kpc²/Msol with optional gas metallicity weight."""

    field: str
    kappa: _RGB
    weight: str | None
    dust_to_metals: float

    def extinction(self, fields: Mapping[str, SimArray]) -> np.ndarray:
        density = _dust_values(fields[self.field], "Msol kpc^-3", self.field)
        density[~np.isfinite(density)] = 0.0
        if np.any(density < 0):
            raise ValueError(f"Negative mass density in {self.field!r}.")
        if self.weight is not None:
            z = _dust_values(fields[self.weight], "1", self.weight)
            z[~np.isfinite(z)] = 0.0
            if np.any((z < 0) | (z > 1)):
                raise ValueError(f"Expected metal mass fractions in [0, 1] for {self.weight!r}.")
            density *= z * self.dust_to_metals
        return density[:, None] * self.kappa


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

    def resolve(self, fields: Mapping[str, SimArray]) -> "_Response":
        """Convert physical parameters once for either numerical backend."""
        weight = field = bounds = None
        reference = 1.0
        center = sigma = 0.0
        if self.weight is not None and self.reference is not None:
            source = fields[self.weight]
            reference = _convert(self.reference, source, self.weight, positive=True)
            weight = np.asarray(source)
        if self.field is not None:
            source = fields[self.field]
            field = np.asarray(source)
            if self.bounds is not None:
                lo, hi = (_convert(v, source, self.field, boundary=True) for v in self.bounds)
                if lo >= hi:
                    raise ValueError("The lower bound must be smaller than the upper bound.")
                bounds = (lo, hi)
            else:
                center = _convert(self.center, source, self.field, positive=self.log)
                sigma = _convert(self.sigma, source, self.field, positive=True)
        # The strict pybind11 descriptor accepts Python floats for its scalars.
        return _Response(
            self.color, float(self.strength), weight, float(reference), field, center, sigma, bounds, self.log
        )


class _Response(NamedTuple):
    """One gas layer in sample units, shared with the optional native kernel."""

    color: _RGB | None
    strength: float
    weight: np.ndarray | None
    reference: float
    field: np.ndarray | None
    center: float
    sigma: float
    bounds: tuple[float, float] | None
    log: bool

    def evaluate(self, valid: np.ndarray, weight_name: str | None) -> np.ndarray:
        """Build one per-kpc coefficient and intersect the shared coverage mask."""
        coefficient = np.full(len(valid), self.strength, dtype=float)
        if self.weight is not None:
            weight = np.asarray(self.weight, dtype=float)
            finite = np.isfinite(weight)
            if np.any(finite & (weight < 0)):
                raise ValueError(f"Negative weights in {weight_name!r}.")
            valid &= finite
            scale = np.where(finite, weight, 0.0) / self.reference
            if self.color is None and self.log:
                scale = np.log1p(scale) / np.log(2.0)
            coefficient *= scale
        if self.field is None:
            return coefficient

        x = np.asarray(self.field, dtype=float)
        # No velocity or temperature measurement is needed for a zero-mass cell.
        finite = np.isfinite(x)
        valid &= finite | (coefficient == 0)
        x = np.where(finite, x, 0.0)
        if self.bounds is not None:
            lo, hi = self.bounds
            return coefficient * ((x >= lo) & (x < hi))
        with np.errstate(over="ignore"):
            if self.log:
                delta = np.log10(x, out=np.full_like(x, -np.inf), where=x > 0) - np.log10(self.center)
            else:
                delta = x - self.center
            return coefficient * np.exp(-0.5 * (delta / self.sigma) ** 2)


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
    """An immutable sum of gas emission, grey absorption and stellar dust extinction.

    Attributes
    ----------
    _layers : tuple[_Layer | _DustLayer, ...], default ()
        Immutable layer sequence. Start empty and use the public builders.

    See Also
    --------
    render : Integrate the transfer prescription through a Cartesian grid.

    Notes
    -----
    Each builder returns a new transfer function. Supply field thresholds as
    numbers in the input units or as pynbody quantities such as "100 km s^-1".
    Colors are Matplotlib names or RGB triples in [0, 1]. Emission strengths are
    linear RGB per kpc. Supply both weight_field and a positive reference to
    multiply the emission by their ratio. These are illustrative coefficients.

    For a constant segment of length L with extinction k and emission per unit
    length j, the emitted contribution is j times (1 - exp(-k L))/k, approaching j
    L for zero extinction. Gas attenuation and wavelength-dependent stellar
    extinction can differ.

    Examples
    --------
    Inspect required fields before measuring a temperature-selected emitter with
    dust.

    >>> from pynbodyext.imaging.volume import TransferFunction
    >>> tf = TransferFunction().gaussian("temp", center="1e6 K", sigma=0.3, log=True, color="orange")
    >>> tf = tf.opacity("rho", reference="1e7 Msol kpc^-3", strength=0.5)
    >>> assert tf.fields == ("temp", "rho")
    """

    _layers: tuple[_Layer | _DustLayer, ...] = ()
    _viz_kind: ClassVar[str] = "transfer_v1"

    def to_dict(self) -> dict[str, Any]:
        """Describe ordered layers with resolved colours and physical thresholds.

        The JSON-compatible description stores three dust coefficients in
        kpc² per solar mass. Other unit-bearing thresholds keep their strings.
        """
        layers = []
        for layer in self._layers:
            params: dict[str, Any]
            if isinstance(layer, _DustLayer):
                params = {"kind": "dust", "field": layer.field, "kappa_kpc2_per_msol": layer.kappa}
                if layer.weight is not None:
                    params.update(metallicity_field=layer.weight, dust_to_metals=layer.dust_to_metals)
            else:
                params = {"strength": float(layer.strength)}
                if layer.reference is not None:
                    params["reference"] = _quantity(layer.reference, "reference", positive=True)
                if layer.color is None:
                    params.update(kind="opacity", field=layer.weight, log=layer.log)
                else:
                    params.update(color=tuple(map(float, layer.color)), weight_field=layer.weight)
                    if layer.field is None:
                        params.update(kind="constant")
                    elif layer.bounds is not None:
                        params.update(kind="tophat", field=layer.field, lower=layer.bounds[0], upper=layer.bounds[1])
                    else:
                        params.update(
                            kind="gaussian", field=layer.field, center=layer.center, sigma=layer.sigma, log=layer.log
                        )
            layers.append(params)
        return {"version": 1, "layers": layers}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Replay only the five supported layer builders with their normal validation."""
        if (
            not isinstance(data, dict)
            or data.keys() != {"version", "layers"}
            or type(data["version"]) is not int
            or data["version"] != 1
            or not isinstance(data["layers"], (tuple, list))
        ):
            raise ValueError("Expected a version 1 transfer description.")
        result = cls()
        for layer in data["layers"]:
            if not isinstance(layer, dict) or not isinstance(layer.get("kind"), str):
                raise ValueError("Each transfer layer must specify its kind.")
            params = layer.copy()
            kind = params.pop("kind")
            try:
                if kind == "dust":
                    kappa = SimArray(params.pop("kappa_kpc2_per_msol"), "kpc^2 Msol^-1")
                    result = result.dust(kappa=kappa, **params)
                elif kind == "opacity":
                    result = result.opacity(**params)
                elif kind == "constant":
                    result = result.constant(**params)
                elif kind == "tophat":
                    result = result.tophat(**params)
                elif kind == "gaussian":
                    result = result.gaussian(**params)
                else:
                    raise ValueError(f"Unknown transfer layer kind {kind!r}.")
            except (TypeError, KeyError) as exc:
                raise ValueError(f"Invalid settings for transfer layer {kind!r}.") from exc
        return result

    @property
    def fields(self) -> tuple[str, ...]:
        """Return the required scalar field names in order of first use."""
        return tuple(dict.fromkeys(n for layer in self._layers for n in (layer.field, layer.weight) if n is not None))

    def _add(self, layer: _Layer | _DustLayer) -> Self:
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
        """Add a unit-peak Gaussian.

        With log=True, center is positive and sigma is in dex.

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

    def dust(
        self, field: str, *, kappa: SimArray, metallicity_field: str | None = None, dust_to_metals: float | None = None
    ) -> Self:
        """Add wavelength-dependent foreground extinction of stellar sources.

        Supply a dust mass density field and three mass extinction coefficients
        in detector RGB order, e.g. a SimArray in cm²/g of dust. For a gas mass
        density instead, supply both the absolute metal mass fraction field and
        a dust-to-metals mass ratio in [0, 1]. Each band contributes an optical
        depth of kappa times the foreground dust mass column. Repeated layers
        add to the grey optical depth. Scattered light is not reintroduced.

        Missing or masked samples are transparent in that dust layer. Finite
        negative densities and fractions outside [0, 1] raise ValueError.
        All named fields are still required for gas-only rendering and compose.
        Dust leaves gas emission, grey transmission and coverage unchanged.
        """
        if (metallicity_field is None) != (dust_to_metals is None):
            raise ValueError("Supply metallicity_field and dust_to_metals together for a gas density.")
        fraction = 1.0
        if metallicity_field is not None:
            _field_name(metallicity_field)
            try:
                fraction = scalar_in_units(dust_to_metals, "1", "dust_to_metals")
            except units.UnitsException as exc:
                raise ValueError("dust_to_metals must be dimensionless.") from exc
            if np.ma.is_masked(dust_to_metals) or not 0 <= fraction <= 1:
                raise ValueError("Supply a dust_to_metals mass fraction in [0, 1].")
        with np.errstate(over="ignore"):
            coeff = _dust_values(kappa, "kpc^2 Msol^-1", "kappa")
        if coeff.shape != (3,) or not np.isfinite(coeff).all() or np.any(coeff < 0):
            raise ValueError("Supply three finite nonnegative mass extinction coefficients for kappa.")
        rgb = (float(coeff[0]), float(coeff[1]), float(coeff[2]))
        return self._add(_DustLayer(_field_name(field), rgb, metallicity_field, fraction))

    def _stellar_opacity(self, fields: Mapping[str, SimArray], opacity: np.ndarray) -> np.ndarray:
        """Expand the per-kpc grey opacity to RGB only for stellar dust extinction."""
        result = opacity
        try:
            with np.errstate(over="raise", invalid="raise"):
                for layer in self._layers:
                    if isinstance(layer, _DustLayer):
                        if result.ndim == 1:
                            result = np.repeat(opacity[:, None], 3, axis=1)
                        result += layer.extinction(fields)
        except FloatingPointError as exc:
            raise ValueError("Stellar extinction coefficients must remain finite.") from exc
        return result

    def compose(
        self, fields: Mapping[str, SimArray], lengths: np.ndarray, offsets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate flat, near-to-far segments with piecewise constant coefficients.

        Supply one sample per field and segment, positive lengths (bare kpc) and
        integer ray offsets starting at 0 and ending at the segment count.
        Equal adjacent offsets specify an empty ray. Missing fields raise
        KeyError. A masked or nonfinite field leaves the segment transparent and removes
        it from valid length, except for window values at zero emission weight.

        Dust fields are required but only affect stellar rays during rendering.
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
        try:
            with np.errstate(over="raise", invalid="raise"):
                emission, opacity, usable = self._coefficients(samples, lengths)
                result = _composite(emission, opacity, usable, offsets.astype(np.intp, copy=False))
                return *result, opacity
        except FloatingPointError as exc:
            raise ValueError("Emission and opacity integrals must remain finite.") from exc

    def _coefficients(
        self, samples: Mapping[str, SimArray], lengths: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        layers = [layer for layer in self._layers if isinstance(layer, _Layer)]
        responses = [layer.resolve(samples) for layer in layers]
        # Amortize descriptor conversion on large batches. Dust affects only stars.
        kernel = _volume_kernel("volume_coefficients") if len(lengths) >= 1024 and layers else None
        if kernel is not None:
            result = kernel(lengths, responses)
            if result is not None:
                emission, opacity, usable = result
                return emission, opacity, usable
        emission = np.zeros((len(lengths), 3))
        opacity = np.zeros_like(lengths)
        if not layers:
            return emission, opacity, lengths
        valid = np.ones(len(lengths), dtype=bool)
        for layer, response in zip(layers, responses, strict=True):
            coefficient = response.evaluate(valid, layer.weight)
            if layer.color is None:
                opacity += coefficient
            else:
                emission += coefficient[:, None] * layer.color
        if not np.isfinite(emission).all() or not np.isfinite(opacity).all():
            raise ValueError("Emission and opacity must remain finite.")
        emission[~valid] = 0
        opacity[~valid] = 0
        return emission, opacity, np.where(valid, lengths, 0.0)
