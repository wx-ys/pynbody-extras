"""Array and kernel annotations for numerical image processing."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias, Union

from numpy.typing import ArrayLike
from pynbody.units import UnitBase

from pynbodyext.util._type import UnitLike

if TYPE_CHECKING:
    from .data import ImageData

__all__ = ["MapLike", "MaskLike", "KernelWidth", "UnitLike"]

#: A map as the layer accepts it: an image, a binned array, or an array.
MapLike: TypeAlias = Union["ImageData", ArrayLike]

#: A per-pixel mask: an array, an image, a binned array — or nothing at all.
MaskLike: TypeAlias = Union[ArrayLike, "ImageData", None]

#: A kernel width: a number (in pixels or in the units of the axes), a pynbody unit,
#: or a ``(y, x)`` pair.  Strings are *not* accepted — ``"1 kpc"`` has to be a
#: number or a unit, so that the conversion is never a guess.
KernelWidth: TypeAlias = float | UnitBase | tuple[float, float]
