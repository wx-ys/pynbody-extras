"""Aligned linear bands with ImageData geometry, diagnostics and operation history."""

from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Self

import numpy as np
from pynbody import units

from pynbodyext.imaging.image import ImageData, ImageOps
from pynbodyext.util._type import ImageWidth
from pynbodyext.util.arrays import unit_label_for_storage

from . import transfer

__all__ = ["MultibandImage"]


def _number(value: float, name: str, *, allow_zero: bool = False) -> float:
    if (
        not isinstance(value, (float, int, np.floating, np.integer))
        or isinstance(value, bool)
        or not np.isfinite(value)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {bound}.")
    return float(value)


def _same_edges(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    return a is b or (a is not None and b is not None and np.array_equal(a, b))


def _same_grid(a: ImageData, b: ImageData) -> bool:
    return (
        a.shape == b.shape
        and (a.x_label, a.y_label) == (b.x_label, b.y_label)
        and a.conversion_context == b.conversion_context
        and unit_label_for_storage(a.x_units) == unit_label_for_storage(b.x_units)
        and unit_label_for_storage(a.y_units) == unit_label_for_storage(b.y_units)
        and _same_edges(a.x_edges, b.x_edges)
        and _same_edges(a.y_edges, b.y_edges)
    )


def _unit_scale(a: ImageData, b: ImageData) -> float:
    source, target = unit_label_for_storage(a.units), unit_label_for_storage(b.units)
    if source == target:
        return 1.0
    if source is None or target is None:
        raise ValueError("Both bands must have known compatible units or both must be unlabelled.")
    try:
        scale = units.Unit(source).ratio(target, **a.conversion_context)
    except (ValueError, KeyError, ArithmeticError, units.UnitsException) as exc:
        raise ValueError(f"Incompatible band units {source!r} and {target!r}.") from exc
    return _number(scale, "Conversion between band units")


def _compare(a: ImageData, b: ImageData, scale: float, color: bool) -> np.ndarray:
    kernel = transfer._volume_kernel("multiband_compare")
    if kernel is not None:
        result = kernel(a.data, b.data, scale, color)
        if result is not None:
            return result
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    out = np.full(a.shape, np.nan)
    if color:
        valid &= (x > 0) & (y > 0)
        out[valid] = -2.5 * (np.log10(x[valid]) - np.log10(y[valid]) + np.log10(scale))
    else:
        with np.errstate(over="ignore"):
            valid &= y != 0
            np.divide(x, y, out=out, where=valid)
            if scale != 1:
                # Fold the unit scale into the exponent for extreme ratios.
                redo = valid & (x != 0) & (np.isinf(out) | (np.abs(out) < np.finfo(float).tiny))
                out *= scale
                if redo.any():
                    mx, ex = np.frexp(x[redo])
                    my, ey = np.frexp(y[redo])
                    ms, es = np.frexp(scale)
                    out[redo] = np.ldexp(mx / my * ms, ex - ey + es)
        out[~np.isfinite(out)] = np.nan
    return out


def _rgb_names(bands: Sequence[str]) -> tuple[str, str, str]:
    if len(bands) != 3 or not all(isinstance(k, str) and k.strip() for k in bands):
        raise ValueError("Select three named bands in red, green, blue order.")
    return bands[0], bands[1], bands[2]


def _stretch(value: np.ndarray, softening: float) -> np.ndarray:
    """Preserve finite asinh values when the scaled argument overflows."""
    out = np.asarray(np.arcsinh(value / softening))
    large = np.isinf(out)
    if large.any():
        out[large] = np.log(value[large]) - np.log(softening) + np.log(2)
    return out


def _to_rgb(
    red: np.ndarray, green: np.ndarray, blue: np.ndarray, *, white: float, softening: float | None
) -> np.ndarray:
    """Display values in each band's numerical scale, with missing samples dark."""
    white = _number(white, "white")
    if softening is not None:
        softening = _number(softening, "softening")
    kernel = transfer._volume_kernel("multiband_rgb")
    if kernel is not None:
        output = kernel(red, green, blue, white, softening)
        if output is not None:
            return output
    rgb = np.stack((red, green, blue), axis=-1, dtype=float)
    rgb[~np.isfinite(rgb)] = 0
    np.maximum(rgb, 0, out=rgb)
    with np.errstate(over="ignore"):
        if softening is None:
            rgb /= white
        else:
            peak = rgb.max(axis=-1, keepdims=True)
            tone = _stretch(peak, softening)
            norm = _stretch(np.asarray(white), softening)
            if norm < 2048 / np.finfo(float).max:
                # The gain can overflow even though a faint channel is still
                # below white. Evaluate asinh(t)/t in log space, using its
                # limit of one when the argument is below rounding precision.
                gain = np.full_like(peak, -np.log(white))
                curved = peak / softening > 1e-8
                gain[curved] += np.log(tone[curved]) + np.log(softening) - np.log(peak[curved])
                with np.errstate(divide="ignore"):
                    return np.exp(np.minimum(np.log(rgb) + gain, 0))
            np.divide(rgb, peak, out=rgb, where=peak > 0)
            rgb *= tone / norm
    return np.clip(rgb, 0, 1, out=rgb)


class MultibandImage(Mapping[str, ImageData]):
    """A read-only mapping of band names to spatially aligned linear images.

    Parameters
    ----------
    images : Mapping[str, ImageData]
        Mapping of band names to co-registered scalar ImageData.

    Returns
    -------
    MultibandImage
        Named measured bands retaining [y, x] geometry.

    See Also
    --------
    RenderResult : Obtain linear channels from a volume render.

    Notes
    -----
    Supply at least one real-valued ImageData on the same grid, including axis
    labels, units, edges and conversion context. Input pixel buffers are shared.
    Index a band to use scalar image operations, e.g. ``obs["i"].gini()``.
    Each operation returns new images. The portable ValueCodec preserves
    the band order and the individual operation histories.

    Convert to display RGB after making any linear channel measurements.

    Examples
    --------
    Use one calibrated image in two registered channels.

    >>> from pynbodyext.imaging.volume import MultibandImage
    >>> import numpy as np
    >>> m = MultibandImage({"red": image, "blue": image})
    >>> assert np.array_equal(m["red"].data, m["blue"].data)
    """

    def __init__(self, images: Mapping[str, ImageData]) -> None:
        if not isinstance(images, Mapping) or not images:
            raise ValueError("Supply a nonempty mapping of band names to images.")
        first = next(iter(images.values()))
        for name, image in images.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Each band needs a nonempty name.")
            if not isinstance(image, ImageData) or image.data.dtype.kind not in "iuf":
                raise TypeError("Each band must be a real-valued ImageData.")
            if image is not first and not _same_grid(first, image):
                raise ValueError(f"Band {name!r} does not share the same image grid.")
        self._images = MappingProxyType(dict(images))

    def __len__(self) -> int:
        return len(self._images)

    def __iter__(self) -> Iterator[str]:
        """Iterate over band names in their original input order."""
        return iter(self._images)

    def __getitem__(self, name: str) -> ImageData:
        """Return the aligned linear image for a named band."""
        return self._images[name]

    def _multiband_payload(self) -> tuple[tuple[str, ImageData], ...]:
        return tuple(self.items())

    @property
    def bands(self) -> tuple[str, ...]:
        """Band names in input order, also used for the default three-band display."""
        return tuple(self)

    def _settings(self, value: Any) -> Mapping[str, Any]:
        if isinstance(value, Mapping):
            if value.keys() != self.keys():
                raise ValueError("Provide one setting for every band with no extra names.")
            return value
        return dict.fromkeys(self, value)

    def psf(self, *, fwhm: ImageWidth | Mapping[str, ImageWidth]) -> Self:
        """Apply ImageData.psf at a common FWHM or one width per band in axis units."""
        widths = self._settings(fwhm)
        return type(self)({name: image.psf(fwhm=widths[name]) for name, image in self.items()})

    def noise(self, *, sigma: float | Mapping[str, float], seed: int) -> Self:
        """Add independent Gaussian noise in band units with one deterministic stream per name."""
        if type(seed) is not int or seed < 0:
            raise ValueError("Supply a nonnegative integer seed.")
        sigmas = self._settings(sigma)
        images = {}
        for name, image in self.items():
            stream = np.random.SeedSequence(seed, spawn_key=tuple(name.encode("utf-8")))
            child = int(stream.generate_state(1, dtype=np.uint64)[0])
            images[name] = image.noise(sigma=_number(sigmas[name], "sigma", allow_zero=True), seed=child)
        return type(self)(images)

    def expose(self, factor: float | Mapping[str, float]) -> Self:
        """Scale linear samples by positive dimensionless gains, preserving units and negative noise."""
        factors = self._settings(factor)
        images = {}
        for name, image in self.items():
            gain = _number(factors[name], "factor")
            values = np.multiply(image.data, gain, dtype=float)
            images[name] = ImageOps(image).derive(values, "expose", {"factor": gain})
        return type(self)(images)

    def _pair(self, first: str, second: str, *, color: bool) -> ImageData:
        a, b = self[first], self[second]
        scale = _unit_scale(a, b)
        data = _compare(a, b, scale, color)
        return ImageOps(a).derive(
            data,
            "color" if color else "ratio",
            {
                "first": first,
                "second": second,
                "scale": scale,
                "second_ops": tuple((op.name, op.params) for op in b.ops),
            },
            label=f"{first} - {second}" if color else f"{first} / {second}",
            units="mag" if color else "1",
        )

    def ratio(self, first: str, second: str) -> ImageData:
        """Divide compatible bands in common units, returning NaN for zero divisors or missing samples."""
        return self._pair(first, second, color=False)

    def color(self, first: str, second: str) -> ImageData:
        """Return -2.5 log10(first/second) in magnitudes for positive fluxes with a common zero point.

        The caller supplies comparable linear calibrations. A rendered visual
        transfer alone does not give a physical photometric calibration.
        Nonpositive and nonfinite samples yield NaN.
        """
        return self._pair(first, second, color=True)

    def to_rgb(
        self, bands: Sequence[str] | None = None, *, white: float = 1.0, softening: float | None = None
    ) -> np.ndarray:
        """Select three display bands and return a (ny, nx, 3) array clipped to [0, 1].

        With exactly three bands, omission selects input order. Supply a fixed
        numerical white point and optional peak asinh scale as in RenderResult.
        Use expose to set the relative channel gains before display. Negative
        and nonfinite samples appear dark only in their own channel.
        """
        r, g, b = _rgb_names(self.bands if bands is None else bands)
        return _to_rgb(self[r].data, self[g].data, self[b].data, white=white, softening=softening)
