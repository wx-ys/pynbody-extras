"""Select particles by geometry, family or field thresholds within a calculator graph."""

from typing import Any, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.family import Family, get_family
from pynbody.filt import (
    Annulus as _Annulus,
    BandPass as _BandPass,
    Cuboid as _Cuboid,
    Disc as _Disc,
    FamilyFilter as _FamilyFilter,
    HighPass as _HighPass,
    LowPass as _LowPass,
    SolarNeighborhood as _SolarNeighborhood,
    Sphere as _Sphere,
)
from pynbody.snapshot import SimSnap
from pynbody.units import UnitBase

from pynbodyext.calculate import CalcRuntime, FilterBase, FilterResult, Param
from pynbodyext.util.arrays import scalar_in_units

__all__ = [
    "Sphere",
    "Ellipsoid",
    "FamilyFilter",
    "Cuboid",
    "Disc",
    "Annulus",
    "BandPass",
    "HighPass",
    "LowPass",
    "SolarNeighborhood",
]

ValueLike: TypeAlias = float | str | UnitBase

ArrayLike: TypeAlias = tuple[float, float, float] | SimArray | np.ndarray

FamilyLike: TypeAlias = Family | str


class VolumeFilter(FilterBase):
    """A filter that defines a volume in the simulation space."""

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        """Return the volume of the filter."""
        raise NotImplementedError


@VolumeFilter.dataclass
class Sphere(VolumeFilter, _Sphere):
    """Spherical selection filter.

    Parameters
    ----------
    radius : float, unit-like, callable, or CalculatorBase
        Sphere radius.  Calculator-valued radii are evaluated in the current
        scope before the mask is built.
    cen : array-like, callable, or CalculatorBase, default: (0, 0, 0)
        Sphere center in position units.
    """

    signature_name = "pynbodyext.filters.Sphere"

    radius: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        return _Sphere(params.radius, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        radius = self.resolve_param_for_sim(sim, "radius", options=options, coerce_unit_string=True)
        return 4.0 / 3.0 * np.pi * radius**3


@VolumeFilter.dataclass
class Ellipsoid(VolumeFilter):
    """Select the open ellipsoid in a column-oriented orthonormal frame.

    Semiaxes a, b and c and center cen use the position field's units.
    Supply a rotation matrix or a PrincipalAxes calculator as axes.
    Center and wrap the snapshot first for an aperture across a box seam.
    """

    signature_name = "pynbodyext.filters.Ellipsoid"

    a: Param[ValueLike] = Param(field_name="pos")
    b: Param[ValueLike] = Param(field_name="pos")
    c: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")
    axes: Param[Any] = Param(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> np.ndarray:
        frame = params.axes
        if isinstance(frame, tuple) and len(frame) == 2:
            frame = frame[1]
        rotation = np.eye(3) if frame is None else np.asarray(frame, dtype=float)
        if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=1e-6, atol=1e-7):
            raise ValueError("axes must be an orthonormal 3 by 3 matrix.")
        lengths = np.asarray([params.a, params.b, params.c], dtype=float)
        if lengths.shape != (3,) or not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("Ellipsoid semiaxes must be finite positive lengths.")
        center = np.asarray(params.cen, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("cen must be a finite position vector.")
        scaled = (np.asarray(sim["pos"]) - center) @ rotation / lengths
        return np.einsum("ij,ij->i", scaled, scaled) < 1

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        a, b, c = (
            self.resolve_param_for_sim(sim, key, options=options, coerce_unit_string=True) for key in ("a", "b", "c")
        )
        return (4 * np.pi / 3) * a * b * c


@FilterBase.dataclass
class FamilyFilter(FilterBase, _FamilyFilter):
    """Select a family and expose its native fields to downstream measurements.

    The public result remains a boolean mask. Intersections retain the family
    constraint without evaluating either operand on a different input.
    """

    signature_name = "pynbodyext.filters.FamilyFilter"
    signature_version = 1

    family: Param[FamilyLike]

    def __post_init__(self) -> None:
        if isinstance(self.family, str):
            self.family = get_family(self.family, False)
        if isinstance(self.family, Family):
            return
        if callable(self.family):
            return
        raise ValueError(
            f"Invalid family parameter: {self.family}. Expected a Family instance, string, or callable returning a Family."
        )

    def calculate(self, sim: SimSnap, params: Any = None) -> Any:
        return _FamilyFilter(params.family)(sim)

    def compute(self, runtime: CalcRuntime, params: Any) -> FilterResult:
        mask = super().compute(runtime, params)
        return FilterResult(mask=mask, source_sim=runtime.sim, family=get_family(params.family, False))


@VolumeFilter.dataclass
class Cuboid(VolumeFilter, _Cuboid):
    """Cuboid selection filter.

    Parameters
    ----------
    x1, y1, z1, x2, y2, z2 : float, unit-like, callable, or CalculatorBase
        Coordinates of the cuboid corners.  Calculator-valued coordinates are
        evaluated in the current scope before the mask is built. Missing y1
        and z1 default to x1. Each missing upper bound negates its lower bound.
    """

    signature_name = "pynbodyext.filters.Cuboid"

    x1: Param[ValueLike] = Param(field_name="pos")
    y1: Param[ValueLike] = Param(default=None, field_name="pos")
    z1: Param[ValueLike] = Param(default=None, field_name="pos")
    x2: Param[ValueLike] = Param(default=None, field_name="pos")
    y2: Param[ValueLike] = Param(default=None, field_name="pos")
    z2: Param[ValueLike] = Param(default=None, field_name="pos")

    def calculate(self, sim, params=None):
        return _Cuboid(params.x1, params.y1, params.z1, params.x2, params.y2, params.z2)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        """Return the volume in cubed position units, retaining explicit lengths without a snapshot."""
        box = _Cuboid(**self.resolve_params_for_sim(sim, options=options))
        first_length = None
        if sim is not None:
            # Use the mask's conversion of boxsize and its single wrap at a seam.
            try:
                bounds = box._get_boundaries(sim)
            except (TypeError, units.UnitsException) as exc:
                raise ValueError("Cuboid requires scalar bounds and a usable boxsize for reversed axes.") from exc
        else:
            bounds = (box.x1, box.y1, box.z1, box.x2, box.y2, box.z2)
            first_length = next((x for x in bounds if units.is_unit_like(x)), None)
            if first_length is not None and any(not units.is_unit_like(x) and x != 0 for x in bounds):
                raise ValueError("Mixing nonzero bare coordinates with lengths requires sim.")

        volume: float | UnitBase = 1.0
        for endpoints in zip(bounds[:3], bounds[3:], strict=True):
            if first_length is None:
                lower, upper = map(float, endpoints)
            else:
                # Only the two endpoints of one axis need a common frame.
                # Use the first length as a fallback for a pair of bare zeros.
                sample = next((x for x in endpoints if units.is_unit_like(x)), first_length)
                source = sample if units.is_unit(sample) else sample.units
                a, h, _ = source.dimensional_project(["a", "h", "kpc"])
                length_unit = units.kpc * units.a**a * units.h**h
                try:
                    lower, upper = (scalar_in_units(x, length_unit, "coordinate") for x in endpoints)
                except units.UnitsException as exc:
                    raise ValueError("Different cosmological factors on one Cuboid axis require sim.") from exc
                volume *= length_unit
            width = upper - lower
            if not np.isfinite(width) or width < 0:
                raise ValueError("Cuboid bounds must be finite and ordered or cross a periodic box.")
            volume *= width
        return volume


@VolumeFilter.dataclass
class Disc(VolumeFilter, _Disc):
    """Disc selection filter."""

    signature_name = "pynbodyext.filters.Disc"

    radius: Param[ValueLike] = Param(field_name="pos")
    height: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        return _Disc(params.radius, params.height, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        radius = self.resolve_param_for_sim(sim, "radius", options=options, coerce_unit_string=True)
        height = self.resolve_param_for_sim(sim, "height", options=options, coerce_unit_string=True)
        return 2 * np.pi * radius**2 * height


@FilterBase.dataclass
class BandPass(FilterBase, _BandPass):
    """Selects particles in a bandpass of a named property

    Parameters
    ----------
    prop: str
        The name of the simulation array to filter on.
    min: ValueLike
        The minimum value of the property. If a string, it is interpreted as a unit string.
    max: ValueLike
        The maximum value of the property. If a string, it is interpreted as a unit string.
    """

    signature_name = "pynbodyext.filters.BandPass"

    prop: str
    min: Param[ValueLike]
    max: Param[ValueLike]

    def calculate(self, sim: SimSnap, params: Any = None) -> Any:
        return _BandPass(params.prop, params.min, params.max)(sim)


@FilterBase.dataclass
class HighPass(FilterBase, _HighPass):
    """Selects particles above a threshold in a named property

    Parameters
    ----------
    prop: str
        The name of the simulation array to filter on.
    min: ValueLike
        The minimum value of the property. If a string, it is interpreted as a unit string.
    """

    signature_name = "pynbodyext.filters.HighPass"

    prop: str
    min: Param[ValueLike]

    def calculate(self, sim: SimSnap, params: Any = None) -> Any:
        return _HighPass(params.prop, params.min)(sim)


@FilterBase.dataclass
class LowPass(FilterBase, _LowPass):
    """Selects particles below a threshold in a named property

    Parameters
    ----------
    prop: str
        The name of the simulation array to filter on.
    max: ValueLike
        The maximum value of the property. If a string, it is interpreted as a unit string.
    """

    signature_name = "pynbodyext.filters.LowPass"

    prop: str
    max: Param[ValueLike]

    def calculate(self, sim: SimSnap, params: Any = None) -> Any:
        return _LowPass(params.prop, params.max)(sim)


@VolumeFilter.dataclass
class Annulus(VolumeFilter, _Annulus):
    """Annulus selection filter.

    Parameters
    ----------
    r1: float, unit-like, callable, or CalculatorBase
        Inner radius of the annulus.  Calculator-valued radii are evaluated in the current scope before the mask is built.
    r2: float, unit-like, callable, or CalculatorBase
        Outer radius of the annulus.  Calculator-valued radii are evaluated in the current scope before the mask is built.
    cen: array-like, callable, or CalculatorBase, default: (0, 0, 0)
        Annulus center in position units.
    """

    signature_name = "pynbodyext.filters.Annulus"

    r1: Param[ValueLike] = Param(field_name="pos")
    r2: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        return _Annulus(params.r1, params.r2, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        r1 = self.resolve_param_for_sim(sim, "r1", options=options, coerce_unit_string=True)
        r2 = self.resolve_param_for_sim(sim, "r2", options=options, coerce_unit_string=True)
        return 4.0 / 3.0 * np.pi * (r2**3 - r1**3)


@VolumeFilter.dataclass
class SolarNeighborhood(VolumeFilter, _SolarNeighborhood):
    """Solar neighborhood selection filter."""

    signature_name = "pynbodyext.filters.SolarNeighborhood"

    r1: Param[ValueLike] = Param(default="5 kpc", field_name="pos")
    r2: Param[ValueLike] = Param(default="10 kpc", field_name="pos")
    height: Param[ValueLike] = Param(default="2 kpc", field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        return _SolarNeighborhood(params.r1, params.r2, params.height, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        r1 = self.resolve_param_for_sim(sim, "r1", options=options, coerce_unit_string=True)
        r2 = self.resolve_param_for_sim(sim, "r2", options=options, coerce_unit_string=True)
        height = self.resolve_param_for_sim(sim, "height", options=options, coerce_unit_string=True)
        return 2 * np.pi * height * (r2**2 - r1**2)
