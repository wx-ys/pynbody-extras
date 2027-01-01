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

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.filters import FilterBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.input import FilterResult
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.util.arrays import scalar_in_units

__all__ = [
    "Sphere",
    "Ellipsoid",
    "FamilyFilter",
    "StellarComponent",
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

    __discover__ = False  # Intermediate base. Only a locally declared flag opts out.

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        """Return the volume of the filter."""
        raise NotImplementedError


@VolumeFilter.dataclass
class Sphere(VolumeFilter, _Sphere):
    """Select particles within a three-dimensional spherical aperture.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    radius : length or calculator
        Aperture radius in position units.
    cen : array-like or calculator, optional
        Three centre coordinates in the position frame, defaulting to the origin.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    Annulus : Select a spherical shell.

    Notes
    -----
    Use the distance from cen in the current view, with pynbody's periodic
    selection when configured. The geometric volume is 4 pi radius³ / 3.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import Sphere
    >>> keep = Sphere(1.5)(sim)
    >>> assert keep.tolist() == [True, True, False]
    """

    signature_name = "pynbodyext.filters.Sphere"
    _static_mask_is_read_only = True

    radius: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        """Return the particle mask for the resolved spherical aperture in the current frame."""
        return _Sphere(params.radius, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        """Compute the sphere's geometric volume from the radius resolved for this snapshot."""
        radius = self.resolve_param_for_sim(sim, "radius", options=options, coerce_unit_string=True)
        return 4.0 / 3.0 * np.pi * radius**3


@VolumeFilter.dataclass
class Ellipsoid(VolumeFilter):
    """Select the interior of an ellipsoid in a column-oriented principal frame.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    a, b, c : length or calculator
        Positive finite semiaxes in position units.
    cen : array-like or calculator, optional
        Three centre coordinates in the position frame, defaulting to the origin.
    axes : array-like or calculator, optional
        Orthonormal 3 by 3 basis, or a pair of moments and basis from PrincipalAxes.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    pynbodyext.properties.PrincipalAxes : Supply the fitted frame.

    Notes
    -----
    For a row vector q = (position - cen) @ axes, keep
    (q_x/a)² + (q_y/b)² + (q_z/c)² < 1. The default basis is the identity.
    Resolve periodic boundaries first. The volume is 4 pi a b c / 3.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import Ellipsoid
    >>> keep = Ellipsoid(1.5, 1, 1)(sim)
    >>> assert keep.tolist() == [True, True, False]
    """

    signature_name = "pynbodyext.filters.Ellipsoid"

    a: Param[ValueLike] = Param(field_name="pos")
    b: Param[ValueLike] = Param(field_name="pos")
    c: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")
    axes: Param[Any] = Param(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> np.ndarray:
        """Select positions strictly inside the ellipsoid after rotation and scaling by its semiaxes."""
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
        """Resolve the three semiaxes and return their product multiplied by four thirds of pi."""
        a, b, c = (
            self.resolve_param_for_sim(sim, key, options=options, coerce_unit_string=True) for key in ("a", "b", "c")
        )
        for length in (a, b, c):
            magnitude = length._scale if isinstance(length, UnitBase) else float(length)
            if not 0 < magnitude < np.inf:
                raise ValueError("Ellipsoid semiaxes must be finite positive lengths.")
        return (4 * np.pi / 3) * a * b * c


@FilterBase.dataclass
class FamilyFilter(FilterBase, _FamilyFilter):
    """Select one particle family and expose its native fields downstream.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    family : str or Family
        Particle family name or pynbody family object.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    Sphere : Combine family membership with an aperture.

    Notes
    -----
    The public mask tests membership in the current view. Both predicates
    of an intersection run on that same input. Use a separate parent scope
    if a child calculation requires a family-specific field.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import FamilyFilter
    >>> keep = FamilyFilter("star")(sim)
    >>> assert keep.tolist() == [True, True, True]
    """

    signature_name = "pynbodyext.filters.FamilyFilter"
    signature_version = 1
    _static_mask_is_read_only = True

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
        """Return a mask marking members of the resolved particle family in the current selection."""
        return _FamilyFilter(params.family)(sim)

    def compute(self, runtime: CalcRuntime, params: Any) -> FilterResult:
        """Bundle the family mask with its source snapshot and family for downstream field access."""
        mask = super().compute(runtime, params)
        return FilterResult(mask=mask, source_sim=runtime.sim, family=get_family(params.family, False))


@FilterBase.dataclass
class StellarComponent(FilterBase):
    """Select a named stellar component from an upstream decomposition.

    Parameters
    ----------
    component : str
        Physical component column or "unclassified".
    source : calculator
        A StellarDecomposition operating on the active mass selection.
    probability : float, optional
        Use a membership threshold in (0, 1] instead of hard labels.

    Returns
    -------
    ndarray of bool
        One flag per input row. Downstream calculators receive a stellar
        view with access to family fields.

    See Also
    --------
    FamilyFilter : Select all stars regardless of component.

    Notes
    -----
    Resolve the classifier on the parent selection before applying this
    predicate. Membership is matched by stellar ID in the current view.
    Retain one common frame for decomposition and downstream measurements.

    Examples
    --------
    For a decomposition plan named plan and a galaxy sim,

    >>> from pynbodyext.filters import StellarComponent
    >>> from pynbodyext.properties import ParamSum
    >>> cut = StellarComponent("cold_disk", source=plan)
    >>> mass = ParamSum("mass").filter(cut)(sim)
    """

    signature_name = "pynbodyext.filters.StellarComponent"

    component: str
    source: Param[Any] = Param(kw_only=True)
    probability: float | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.source, CalculatorBase):
            raise TypeError("source must be a decomposition calculator.")

    def calculate(self, sim: SimSnap, params: Any = None) -> np.ndarray:
        """Align the resolved membership to the active snapshot by ID."""
        if not callable(getattr(params.source, "mask", None)):
            raise TypeError("source must provide stellar component membership.")
        return params.source.mask(sim, self.component, probability=self.probability)

    def compute(self, runtime: CalcRuntime, params: Any) -> FilterResult:
        """Retain native stellar fields for downstream properties."""
        mask = super().compute(runtime, params)
        return FilterResult(mask=mask, source_sim=runtime.sim, family=get_family("star", False))


@VolumeFilter.dataclass
class Cuboid(VolumeFilter, _Cuboid):
    """Select a Cartesian box from two opposite corners.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    x1, y1, z1 : length or calculator
        First corner in position units. Missing y1 and z1 use x1.
    x2, y2, z2 : length or calculator, optional
        Second corner. An omitted coordinate negates the corresponding lower coordinate.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    Sphere : Use a radial rather than axis-aligned aperture.

    Notes
    -----
    The geometric volume is the product of the three resolved side lengths.
    Use a negative lower corner for a symmetric box. The underlying pynbody
    predicate resolves periodic bounds when the snapshot supplies a box size.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import Cuboid
    >>> keep = Cuboid(-1.5)(sim)
    >>> assert keep.tolist() == [True, True, False]
    """

    signature_name = "pynbodyext.filters.Cuboid"

    x1: Param[ValueLike] = Param(field_name="pos")
    y1: Param[ValueLike] = Param(default=None, field_name="pos")
    z1: Param[ValueLike] = Param(default=None, field_name="pos")
    x2: Param[ValueLike] = Param(default=None, field_name="pos")
    y2: Param[ValueLike] = Param(default=None, field_name="pos")
    z2: Param[ValueLike] = Param(default=None, field_name="pos")

    def calculate(self, sim, params=None):
        """Test particle positions against the resolved axis-aligned box using pynbody's periodic bounds."""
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
    """Select an open cylinder perpendicular to the current z-axis.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    radius : length or calculator
        Outer cylindrical radius in position units.
    height : length or calculator
        Half-thickness above and below the xy plane.
    cen : array-like or calculator, optional
        Three centre coordinates in the position frame, defaulting to the origin.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    SolarNeighborhood : Excise the inner cylinder.

    Notes
    -----
    With offsets about cen, require dx²+dy² < radius² and |dz| < height.
    The full thickness is 2 height. Align the disc and resolve periodic
    boundaries before applying the cut.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import Disc
    >>> keep = Disc(1.5, 0.5)(sim)
    >>> assert keep.tolist() == [True, True, False]
    """

    signature_name = "pynbodyext.filters.Disc"

    radius: Param[ValueLike] = Param(field_name="pos")
    height: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        """Select particles inside the given cylindrical radius and vertical half-height about the centre."""
        return _Disc(params.radius, params.height, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        """Compute the cylinder volume using twice the resolved height as its full thickness."""
        radius = self.resolve_param_for_sim(sim, "radius", options=options, coerce_unit_string=True)
        height = self.resolve_param_for_sim(sim, "height", options=options, coerce_unit_string=True)
        return 2 * np.pi * radius**2 * height


@FilterBase.dataclass
class BandPass(FilterBase, _BandPass):
    """Select particles strictly inside an interval of field values.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    prop : str
        Particle field to compare, including a derived scalar available on this selection.
    min, max : scalar or unit-like
        Open lower and upper bounds in field units.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    HighPass : Apply only the lower cut.

    Notes
    -----
    Keep min < prop < max. Both comparisons must hold for the same
    particle. Neither endpoint contributes.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import BandPass
    >>> keep = BandPass("mass", 1., 3.)(sim)
    >>> assert keep.tolist() == [False, True, False]
    """

    signature_name = "pynbodyext.filters.BandPass"
    _static_mask_is_read_only = True

    prop: str
    min: Param[ValueLike]
    max: Param[ValueLike]

    def calculate(self, sim: SimSnap, params: Any = None) -> Any:
        """Return a mask selecting field values strictly between the resolved lower and upper limits."""
        return _BandPass(params.prop, params.min, params.max)(sim)


@FilterBase.dataclass
class HighPass(FilterBase, _HighPass):
    """Select particles strictly above a scalar threshold.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    prop : str
        Particle field to compare, including a derived scalar available on this selection.
    min : scalar or unit-like
        Strict threshold in field units.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    LowPass : Select values below a cut.

    Notes
    -----
    Keep prop > min. Equality and NaN fail the comparison.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import HighPass
    >>> keep = HighPass("mass", 2.)(sim)
    >>> assert keep.tolist() == [False, False, True]
    """

    signature_name = "pynbodyext.filters.HighPass"
    _static_mask_is_read_only = True

    prop: str
    min: Param[ValueLike]

    def calculate(self, sim: SimSnap, params: Any = None) -> Any:
        """Select particles whose named field strictly exceeds the resolved minimum."""
        return _HighPass(params.prop, params.min)(sim)


@FilterBase.dataclass
class LowPass(FilterBase, _LowPass):
    """Select particles strictly below a scalar threshold.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    prop : str
        Particle field to compare, including a derived scalar available on this selection.
    max : scalar or unit-like
        Strict threshold in field units.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    HighPass : Select values above a cut.

    Notes
    -----
    Keep prop < max. Equality and NaN fail the comparison.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import LowPass
    >>> keep = LowPass("mass", 2.)(sim)
    >>> assert keep.tolist() == [True, False, False]
    """

    signature_name = "pynbodyext.filters.LowPass"
    _static_mask_is_read_only = True

    prop: str
    max: Param[ValueLike]

    def calculate(self, sim: SimSnap, params: Any = None) -> Any:
        """Select particles whose named field is strictly below the resolved maximum."""
        return _LowPass(params.prop, params.max)(sim)


@VolumeFilter.dataclass
class Annulus(VolumeFilter, _Annulus):
    """Select a spherical shell by excluding the inner sphere.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    r1, r2 : length or calculator
        Inner and outer radii in position units.
    cen : array-like or calculator, optional
        Three centre coordinates in the position frame, defaulting to the origin.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    SolarNeighborhood : Use a cylindrical ring of finite thickness.

    Notes
    -----
    Use Sphere(r2) intersected with the complement of Sphere(r1).
    The shell volume is 4 pi (r2³-r1³)/3. Both apertures share cen.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import Annulus
    >>> keep = Annulus(0.5, 1.5)(sim)
    >>> assert keep.tolist() == [False, True, False]
    """

    signature_name = "pynbodyext.filters.Annulus"

    r1: Param[ValueLike] = Param(field_name="pos")
    r2: Param[ValueLike] = Param(field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        """Return the mask inside the outer sphere with the concentric inner sphere removed."""
        return _Annulus(params.r1, params.r2, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        """Resolve both radii and subtract the inner sphere's volume from the outer volume."""
        r1 = self.resolve_param_for_sim(sim, "r1", options=options, coerce_unit_string=True)
        r2 = self.resolve_param_for_sim(sim, "r2", options=options, coerce_unit_string=True)
        return 4.0 / 3.0 * np.pi * (r2**3 - r1**3)


@VolumeFilter.dataclass
class SolarNeighborhood(VolumeFilter, _SolarNeighborhood):
    """Select a cylindrical annulus with finite vertical extent.

    Apply the predicate to the active view. Pass it to a calculator's
    filter method to restrict that calculation without changing the input.

    Parameters
    ----------
    r1, r2 : length or calculator
        Inner and outer radii in position units.
    height : length or calculator
        Half-thickness in position units.
    cen : array-like or calculator, optional
        Three centre coordinates in the position frame, defaulting to the origin.

    Returns
    -------
    ndarray of bool
        One membership flag per particle in the current view.

    See Also
    --------
    Annulus : Use a three-dimensional spherical shell.

    Notes
    -----
    Use Disc(r2, height) with the inner disc removed. The volume is
    2 pi height (r2²-r1²). Align the z-axis with the disc normal first.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> from pynbodyext.filters import SolarNeighborhood
    >>> keep = SolarNeighborhood(0.5, 1.5, 1)(sim)
    >>> assert keep.tolist() == [False, True, False]
    """

    signature_name = "pynbodyext.filters.SolarNeighborhood"

    r1: Param[ValueLike] = Param(default="5 kpc", field_name="pos")
    r2: Param[ValueLike] = Param(default="10 kpc", field_name="pos")
    height: Param[ValueLike] = Param(default="2 kpc", field_name="pos")
    cen: Param[ArrayLike] = Param(default=(0, 0, 0), field_name="pos")

    def calculate(self, sim, params=None):
        """Select a cylindrical ring by removing the inner disc at the same vertical half-height."""
        return _SolarNeighborhood(params.r1, params.r2, params.height, params.cen)(sim)

    def volume(self, sim: SimSnap | None = None, *, options: Any | None = None) -> float | UnitBase:
        """Multiply the resolved annular area by twice the vertical half-height."""
        r1 = self.resolve_param_for_sim(sim, "r1", options=options, coerce_unit_string=True)
        r2 = self.resolve_param_for_sim(sim, "r2", options=options, coerce_unit_string=True)
        height = self.resolve_param_for_sim(sim, "height", options=options, coerce_unit_string=True)
        return 2 * np.pi * height * (r2**2 - r1**2)
