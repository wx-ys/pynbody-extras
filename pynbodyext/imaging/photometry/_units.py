"""Convert scalar model parameters in the reference detector frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pynbody import units

from pynbodyext.imaging.registration import fixed_unit
from pynbodyext.util.arrays import scalar_in_units, unit_label_for_storage

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData


def dimension(name: str) -> str:
    field = name.split(".", 1)[1]
    if field in ("x0", "y0", "re", "h", "sigma", "rb", "a", "r0", "h_outer", "width"):
        return "length"
    # Keep the band suffix on flux and sky terms. Filter calibrations differ.
    return field


def _length(image: ImageData, reference: ImageData) -> Any:
    if image.conversion_context != reference.conversion_context:
        return fixed_unit(reference.x_units, reference.conversion_context)
    return reference.x_units


def flux_unit(image: ImageData, reference: ImageData, surface: bool) -> str | None:
    label = unit_label_for_storage(image.units)
    if not surface or label is None:
        return label
    length = unit_label_for_storage(_length(image, reference))
    if length is None:
        return label
    try:
        return unit_label_for_storage(units.Unit(label) * units.Unit(length) ** 2)
    except (units.UnitsException, KeyError, ValueError):
        return f"({label}) ({length})^2"


@dataclass(frozen=True)
class Calibration:
    """Bare numbers use the common x unit, degrees or the corresponding band scale."""

    images: dict[str, ImageData]
    surface: bool

    def __call__(self, value: Any, path: str) -> float:
        reference = next(iter(self.images.values()))
        key, _, band = path.partition("@")
        image = self.images[band] if band else reference
        target: Any = None
        if dimension(path) == "length":
            target = reference.x_units
        elif key.endswith(".pa"):
            target = "deg"
        elif key.endswith(".flux"):
            target = flux_unit(image, reference, self.surface)
        elif key == "sky.level":
            target = image.units
        elif key in ("sky.dx", "sky.dy") and image.units is not None:
            length = _length(image, reference)
            target = image.units if length is None else units.Unit(image.units) / units.Unit(length)
        try:
            return scalar_in_units(value, target, path, **image.conversion_context)
        except (units.UnitsException, KeyError, ArithmeticError) as exc:
            raise ValueError(f"Incompatible units for {path}.") from exc
