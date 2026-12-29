"""Validate detector registration, selection, uncertainties and data objectives."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.imaging.image import ImageData, as_image
from pynbodyext.imaging.image._arrays import aligned_mask, validity_mask
from pynbodyext.imaging.registration import check_edges, factor
from pynbodyext.util.arrays import array_unit_source, scalar_in_units, unit_label_for_storage

from ._covariance import Dense, Periodic, whitening
from ._grid import Grid
from ._model import Guess, in_band

Objective = str | Callable[[np.ndarray, np.ndarray], np.ndarray]


def _registered(image: ImageData, reference: ImageData) -> None:
    if image.shape != reference.shape:
        raise ValueError("All images must share a detector shape.")
    if any(a and b and a != b for a, b in ((image.x_label, reference.x_label), (image.y_label, reference.y_label))):
        raise ValueError("Image axis labels do not match.")
    check_edges(
        image,
        (reference.x_edges, reference.y_edges),
        (reference.x_units, reference.y_units),
        reference.conversion_context,
    )


def _scalar(value: Any, image: ImageData, name: str) -> float:
    target = image.units
    try:
        if name == "variance" and target is not None:
            source = array_unit_source(value)
            if isinstance(value, str) or units.has_unit(source) or units.is_unit(source):
                target = units.Unit(target) ** 2
        return scalar_in_units(value, target, name, **image.conversion_context)
    except (units.UnitsException, KeyError, ArithmeticError) as exc:
        raise ValueError(f"Incompatible units for {name}.") from exc


def _field(value: Any, image: ImageData, name: str) -> np.ndarray:
    """Interpret bare arrays in image units. Convert a labelled field before use."""
    if np.ndim(value) == 0:
        return np.full(image.shape, _scalar(value, image, name))
    field = as_image(value)
    if isinstance(value, ImageData) or getattr(value, "bins", None) is not None:
        _registered(field, image)
    if field.shape != image.shape or field.data.dtype.kind not in "iuf":
        raise ValueError(f"{name} must match the image shape and be real.")
    data = np.asarray(field.data, dtype=float)
    unit, context = field.units, field.conversion_context
    if unit_label_for_storage(unit) is not None:
        target = image.units
        if name == "variance":
            if unit_label_for_storage(target) is None:
                raise ValueError("A labelled variance requires image units.")
            target = units.Unit(target) ** 2
        data = data * factor(unit, target, context, image.conversion_context)
    return data


def _selection(mask: Any, image: ImageData) -> np.ndarray:
    if isinstance(mask, ImageData) or getattr(mask, "bins", None) is not None:
        _registered(as_image(mask), image)
    return validity_mask(np.zeros(image.shape), aligned_mask(mask))


def _poisson(predicted: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Signed square root of twice the Poisson log-likelihood ratio."""
    if np.any(predicted < 0):
        raise ValueError("Poisson means must be nonnegative.")
    score = predicted.copy()
    positive = data > 0
    d, m = data[positive], predicted[positive]
    # Keep a finite search residual outside the support. The final likelihood
    # separately rejects any zero model where a positive count was observed.
    ratio = m / d
    z = ratio - 1
    near = abs(z) < 1e-4
    # A positive subnormal mean can vanish in the quotient. Take the two
    # logarithms separately in this tail, even if the quotient is zero.
    tiny = np.finfo(float).tiny
    tail = ratio < tiny
    log_ratio = np.log(np.maximum(ratio, tiny))
    if np.any(tail):
        log_ratio[tail] = np.log(np.maximum(m[tail], np.finfo(float).smallest_subnormal)) - np.log(d[tail])
    term = z - log_ratio
    t = (m[near] - d[near]) / d[near]
    term[near] = t * t * (0.5 + t * (-1 / 3 + t * (0.25 - 0.2 * t)))
    score[positive] = d * term
    return np.sign(predicted - data) * np.sqrt(2 * np.maximum(score, 0))


@dataclass(frozen=True)
class Band:
    name: str
    image: ImageData
    grid: Grid
    valid: np.ndarray
    aperture: np.ndarray
    background: np.ndarray
    data: np.ndarray
    sigma: np.ndarray | None
    objective: Objective
    softening: float | None
    noise: Dense | Periodic | None = None

    def whiten(self, values: np.ndarray) -> np.ndarray:
        """Apply the same metric to vectors of pixels and columns of the design."""
        if self.noise is not None:
            return self.noise.whiten(values)
        if self.sigma is None:
            return values
        return values / (self.sigma if values.ndim == 1 else self.sigma[:, None])

    def integrate(self, pixels: np.ndarray, selection: np.ndarray | None = None) -> float:
        """Sum detector flux on one selection, defaulting to the declared aperture."""
        integrated = pixels * self.grid.area if self.grid.surface_brightness else pixels
        return float(np.sum(integrated[self.aperture if selection is None else selection]))

    def residual(self, model: np.ndarray) -> np.ndarray:
        if callable(self.objective):
            result = np.asarray(self.objective(model, self.data), dtype=float)
            if result.shape != self.data.shape or not np.all(np.isfinite(result)):
                raise ValueError("A custom objective must return a finite residual per valid pixel.")
            return result
        if self.objective == "poisson":
            return _poisson(model, self.data)
        if self.softening is not None:
            return np.arcsinh(model / self.softening) - np.arcsinh(self.data / self.softening)
        return self.whiten(model - self.data)

    @property
    def weights(self) -> np.ndarray:
        values = self.data - self.background[self.valid]
        if self.grid.surface_brightness:
            values = values * self.grid.area[self.valid]
        return np.maximum(values, 0)


def _mass_surface(image: ImageData) -> bool | None:
    """Distinguish integrated mass and surface density, including cosmological factors."""
    if unit_label_for_storage(image.units) is None:
        return None
    try:
        mass, length, *_ = units.Unit(image.units).dimensional_project(["kg", "m", "a", "h"])
    except (units.UnitsException, ValueError, KeyError):
        return None
    if mass != 1 or length not in (0, -2):
        return None
    return bool(length == -2)


def interpretation(images: tuple[ImageData, ...], kind: str, surface: bool | None) -> tuple[str, bool]:
    if kind not in ("auto", "mass", "light"):
        raise ValueError("Choose kind='auto', 'mass' or 'light'.")
    measures = {_mass_surface(im) for im in images}
    if len(measures) > 1:
        raise ValueError("Do not mix labelled masses, densities and other measurements across bands.")
    measure = measures.pop()
    if measure is not None:
        if kind == "light" or (surface is not None and surface is not measure):
            raise ValueError("Photometry settings conflict with the image mass units.")
        if measure:
            try:
                length, *_ = units.Unit(images[0].x_units).dimensional_project(["m", "a", "h"])
            except (units.UnitsException, ValueError, KeyError, TypeError, AttributeError):
                length = None
            if length != 1:
                raise ValueError("A labelled mass surface density requires length axes.")
        return "mass", measure
    return ("light" if kind == "auto" else kind), False if surface is None else surface


def detectors(image: ImageData | Mapping[str, ImageData]) -> dict[str, ImageData]:
    if isinstance(image, ImageData):
        return {"": image}
    if (
        isinstance(image, Mapping)
        and image
        and all(
            isinstance(k, str) and k.strip() and "@" not in k and isinstance(v, ImageData) for k, v in image.items()
        )
    ):
        return {k: image[k] for k in sorted(image)}
    raise TypeError("Supply an ImageData or a nonempty mapping of named images.")


def prepare(
    image: ImageData | Mapping[str, ImageData],
    *,
    kind: str,
    objective: Objective,
    psf: Any,
    psf_oversample: Any,
    mask: Any,
    variance: Any,
    covariance: Any = None,
    noise_power: Any = None,
    background: Any,
    aperture: Any,
    surface_brightness: bool | None,
    order: int,
    softening: Any,
) -> tuple[list[Band], str]:
    images = detectors(image)
    kind, surface_brightness = interpretation(tuple(images.values()), kind, surface_brightness)
    names = tuple(images)
    reference = images[names[0]]
    noise_fields = sum(value is not None for value in (variance, covariance, noise_power))
    if objective == "auto":
        objective = "gaussian" if noise_fields else "linear"
    if not callable(objective) and objective not in ("linear", "asinh", "gaussian", "poisson"):
        raise ValueError("Unknown fit objective.")
    if noise_fields != int(objective == "gaussian"):
        raise ValueError("Use exactly one of variance, covariance or noise_power only with the Gaussian objective.")
    if (objective == "asinh") != (softening is not None):
        raise ValueError("Specify a positive softening only for the asinh objective.")
    if objective == "poisson" and (kind != "light" or surface_brightness):
        raise ValueError("Poisson requires raw counts, incompatible with mass or surface brightness.")
    result = []
    for name, im in images.items():
        if im is not reference:
            _registered(im, reference)
        if im.data.dtype.kind not in "iuf":
            raise ValueError("Each image must contain real pixels.")
        sampling = in_band(psf_oversample, name, names)
        grid = Grid.prepare(reference, in_band(psf, name, names), order, surface_brightness, sampling)
        valid = np.isfinite(im.data) & _selection(in_band(mask, name, names), im)
        field = _selection(in_band(aperture, name, names), im)
        bg = _field(in_band(background, name, names), im, "background")
        if not np.all(np.isfinite(bg)):
            raise ValueError("The known background must be finite.")
        sigma = soft = None
        if variance is not None:
            var = _field(in_band(variance, name, names), im, "variance")
            valid &= np.isfinite(var)
            if np.any(var[valid] <= 0):
                raise ValueError("Included Gaussian pixels require positive variance.")
            sigma = np.sqrt(var[valid])
        if softening is not None:
            soft = _scalar(in_band(softening, name, names), im, "softening")
            if soft <= 0:
                raise ValueError("The asinh softening must be positive.")
        if not valid.any():
            raise ValueError("Each band requires at least one valid pixel.")
        data = np.asarray(im.data[valid], dtype=float)
        if objective == "poisson" and (np.any(data < 0) or np.any(data != np.floor(data)) or np.any(bg < 0)):
            raise ValueError("Use nonnegative integer counts and nonnegative background for Poisson.")
        noise = None
        if covariance is not None or noise_power is not None:
            noise = whitening(im, valid, in_band(covariance, name, names), in_band(noise_power, name, names))
        result.append(Band(name, im, grid, valid, field, bg, data, sigma, objective, soft, noise))
    return result, kind


def initial(bands: list[Band], sky: bool) -> Guess:
    """Seed the common ellipse from positive flux moments in the strongest pixels."""
    band = bands[0]
    x, y = band.grid.centres
    valid = band.valid
    weights = band.weights
    if sky:
        weights = np.maximum(weights - np.median(weights), 0)
    size = max(float(np.median(width)) for width in band.grid.widths)
    if not np.any(weights):
        weights = np.ones_like(weights)
    xy = np.array([a[valid] for a in np.meshgrid(x, y)])
    center = np.average(xy, axis=1, weights=weights)
    centered = xy - center[:, None]
    cov = (centered * weights) @ centered.T / weights.sum()
    eig, vec = np.linalg.eigh(cov)
    q = float(np.clip(np.sqrt(max(eig[0], 0) / eig[1]), 0.15, 0.95)) if eig[1] > 0 else 0.8
    pa = float(np.degrees(np.arctan2(*vec[::-1, 1])) % 180)
    major, minor = vec[:, ::-1].T @ centered
    r = np.hypot(major, minor / q)
    idx = np.argsort(r)
    half = r[idx[np.searchsorted(np.cumsum(weights[idx]), np.sum(weights) / 2)]]
    flux = {b.name: float(np.sum(b.weights)) or 1 for b in bands}
    return Guess(float(center[0]), float(center[1]), q, pa, max(float(half), size), flux)
