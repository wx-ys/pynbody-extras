"""Scalar projected gas queries on Cartesian grids and coverage on a measured column."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public annotation
from dataclasses import asdict, dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.post import Post

from . import _gas_maps as _maps
from .arrays import BinsArray, Field2D
from .extensions import BinQuery, _request, derived
from .registries import DEFAULT_REGISTRY

if TYPE_CHECKING:
    from .result import BinNDResult


def _query(name: str, **params: Any) -> BinQuery[BinsArray]:
    spec = DEFAULT_REGISTRY.definition(name)
    if spec is None:
        raise ValueError(f"Missing map query definition for {name!r}.")
    return _request(spec, params)


def _require_field(field: str) -> None:
    if not isinstance(field, str) or not field.strip():
        raise ValueError("Gas map queries require nonempty field names.")


_SZ = ("optical_depth", "compton_y", "ksz_delta_t_over_t")
_XRAY = ("xray_luminosity", "xray_surface_brightness")


@dataclass(frozen=True)
class GasProjectionQueries:
    """Request one scalar SZ or source-frame X-ray map from a common calculation."""

    pixel_area: ClassVar[str] = "pixel_area"
    count: ClassVar[str] = "count"
    sz: bool
    electron_field: str
    temperature_field: str
    hydrogen_field: str
    xray_coefficient_field: str | None
    emissivity_field: str | None

    def __post_init__(self) -> None:
        _maps.validate_projection(self)
        _require_field(self.electron_field)
        _require_field(self.hydrogen_field)

    def _require(self, name: str) -> None:
        if name in _SZ and not self.sz:
            raise ValueError("Enable SZ to select this map.")
        if name in _XRAY and self.emissivity_field is None and self.xray_coefficient_field is None:
            raise ValueError("Supply an X-ray coefficient or emissivity field to select this map.")

    def _select(self, name: str) -> BinQuery[BinsArray]:
        self._require(name)
        return _query(name, **asdict(self))

    @property
    def optical_depth(self) -> BinQuery[BinsArray]:
        """Request the Thomson optical depth of the projected gas."""
        return self._select("optical_depth")

    @property
    def compton_y(self) -> BinQuery[BinsArray]:
        """Request the projected thermal Sunyaev-Zeldovich Compton y parameter."""
        return self._select("compton_y")

    @property
    def ksz_delta_t_over_t(self) -> BinQuery[BinsArray]:
        """Request the fractional temperature shift from the kinetic Sunyaev-Zeldovich effect."""
        return self._select("ksz_delta_t_over_t")

    @property
    def xray_luminosity(self) -> BinQuery[BinsArray]:
        """Request the source-frame X-ray luminosity in each projected pixel."""
        return self._select("xray_luminosity")

    @property
    def xray_surface_brightness(self) -> BinQuery[BinsArray]:
        """Request the source-frame X-ray surface brightness of the selected gas."""
        return self._select("xray_surface_brightness")


def gas_projection(
    *,
    sz: bool = True,
    electron_field: str = "ne",
    temperature_field: str = "temp",
    hydrogen_field: str = "nH",
    xray_coefficient_field: str | None = None,
    emissivity_field: str | None = None,
) -> GasProjectionQueries:
    """Select optically thin SZ and X-ray fields on a gas-only Cartesian grid.

    Every particle deposits its full volume in the pixel containing its centre.
    Set sz=False to use only the supplied band coefficient or emissivity.
    No ionization, spectral or absorption model is assumed.
    """
    return GasProjectionQueries(
        sz, electron_field, temperature_field, hydrogen_field, xray_coefficient_field, emissivity_field
    )


@dataclass(frozen=True)
class ColumnDensityQueries:
    """Total and per-temperature-phase columns in cm^-2, each in native bin order."""

    pixel_area: ClassVar[str] = "pixel_area"
    count: ClassVar[str] = "count"
    column_density: BinQuery[BinsArray]
    phase_columns: tuple[BinQuery[BinsArray], ...]


@dataclass(frozen=True)
class _Species:
    number_field: str | None
    element_field: str | None
    atomic_mass: float | None
    ion_fraction_field: str | None
    temperature_cuts: tuple[float, ...]
    temperature_field: str

    def __post_init__(self) -> None:
        _maps.validate_columns(self)
        if self.number_field is not None:
            _require_field(self.number_field)
        if self.atomic_mass is not None and self.atomic_mass <= 0:
            raise ValueError("atomic_mass must be positive.")
        _maps.temperature_cuts(self.temperature_cuts)


def column_density(
    number_field: str | None = None,
    *,
    element_field: str | None = None,
    atomic_mass: Any = None,
    ion_fraction_field: str | None = None,
    temperature_cuts: Any = (),
    temperature_field: str = "temp",
) -> ColumnDensityQueries:
    """Select a total species map and one scalar map per temperature phase.

    Supply a number density field or an element mass fraction with atomic mass
    in g and optional ion fraction. Bare temperature cuts are in K. Ties belong
    to the hotter phase. No ionization model is evaluated.
    """
    if units.has_units(temperature_cuts):
        temperature_cuts = temperature_cuts.in_units("K")
    if np.ndim(temperature_cuts) != 1:
        raise ValueError("temperature_cuts must be a one-dimensional sequence.")
    cuts = tuple(_maps._scalar(c, "K", "temperature_cuts") for c in temperature_cuts)
    mass = None if atomic_mass is None else _maps._scalar(atomic_mass, "g", "atomic_mass")
    params = asdict(_Species(number_field, element_field, mass, ion_fraction_field, cuts, temperature_field))
    return ColumnDensityQueries(
        _query("column_density", **params),
        tuple(_query("phase_column", **params, phase=i) for i in range(len(cuts) + 1)),
    )


def _field(bins: BinNDResult, data: dict[str, Any], name: str, phase: int | None = None) -> BinsArray:
    provenance = {key: data[key] for key in ("x_axis", "y_axis", "los_axis")}
    value = data[name] if phase is None else data["phase_columns"][..., phase]
    return BinsArray(bins, value, name=name, provenance=provenance)


def _register_projection(name: str) -> None:
    @derived(
        name=name,
        ndim=2,
        condition=_maps.cartesian,
        coordinates=_maps.CARTESIAN_PLANES,
        version=1,
        raw=True,
        particles=("pos", "mass", "rho"),
        hidden=name in _XRAY,
    )
    def projection(
        bins: BinNDResult,
        *,
        sz: bool = True,
        electron_field: str = "ne",
        temperature_field: str = "temp",
        hydrogen_field: str = "nH",
        xray_coefficient_field: str | None = None,
        emissivity_field: str | None = None,
    ) -> BinsArray:
        settings = gas_projection(
            sz=sz,
            electron_field=electron_field,
            temperature_field=temperature_field,
            hydrogen_field=hydrogen_field,
            xray_coefficient_field=xray_coefficient_field,
            emissivity_field=emissivity_field,
        )
        settings._require(name)
        data = bins.queries.group(("gas_projection", settings), lambda: _maps.project_gas(bins.sim, settings, bins))
        return _field(bins, data, name)


def _register_column(name: str) -> None:
    @derived(
        name=name,
        ndim=2,
        condition=_maps.cartesian,
        coordinates=_maps.CARTESIAN_PLANES,
        version=1,
        raw=True,
        particles=("pos", "mass"),
        hidden=True,
    )
    def column(
        bins: BinNDResult,
        *,
        number_field: str | None = None,
        element_field: str | None = None,
        atomic_mass: float | None = None,
        ion_fraction_field: str | None = None,
        temperature_cuts: tuple[float, ...] = (),
        temperature_field: str = "temp",
        phase: int | None = None,
    ) -> BinsArray:
        settings = _Species(
            number_field, element_field, atomic_mass, ion_fraction_field, temperature_cuts, temperature_field
        )
        if (name == "phase_column") != (phase is not None) or (
            phase is not None and (type(phase) is not int or not 0 <= phase <= len(temperature_cuts))
        ):
            raise ValueError("Select one phase per temperature interval.")
        data = bins.queries.group(("column_density", settings), lambda: _maps.project_columns(bins.sim, settings, bins))
        return _field(bins, data, name, phase)


@cache
def register() -> None:
    """Install the gas field recipes once for the live and planned query views."""
    for name in (*_SZ, *_XRAY):
        _register_projection(name)
    for name in ("column_density", "phase_column"):
        _register_column(name)

    @derived(
        name="pixel_area",
        ndim=2,
        condition=_maps.cartesian,
        coordinates=_maps.CARTESIAN_PLANES,
        version=1,
        raw=True,
        particles=("pos",),
    )
    def area(bins: BinNDResult) -> SimArray:
        return _maps._grid(bins.sim, bins)[0]["pixel_area"]


def covering_fraction(
    result: Mapping[str, Any] | Field2D,
    threshold: Any,
    radial_edges: Any,
    *,
    mask: np.ndarray | None = None,
    pa_deg: float = 0.0,
    half_angle_deg: float = 90.0,
) -> dict[str, SimArray]:
    """Area at or above a column threshold in annuli about the origin.

    Pass a measured column field or a ColumnDensity mapping. Bare thresholds
    are in cm^-2 and radii in kpc. Masks use bin order. Finite measured zeros
    count as valid area. Optional opposing sectors are measured in degrees
    from the first coordinate towards the second.

    Parameters
    ----------
    result : Field2D or mapping
        Column map in bin order, with x_edges, y_edges and pixel_area.
    threshold : scalar
        Inclusive column cut in cm^-2.
    radial_edges : array-like
        Increasing annular boundaries about the origin in kpc.
    mask : ndarray of bool, optional
        True selects observed pixels, with the column shape.
    pa_deg : float, optional
        Sector centre angle measured from x toward y.
    half_angle_deg : float, optional
        Half-width of each opposing sector. 90 uses all azimuths.

    Returns
    -------
    dict of SimArray
        valid_area and covered_area in kpc² and their dimensionless covering_fraction,
        with radial_edges and threshold. No valid area yields NaN.

    See Also
    --------
    ColumnDensity : Project a species into a column map.
    pynbodyext.calculate.bins.gas_maps.ColumnCoverage : Attach coverage to a field plan.

    Notes
    -----
    Assign whole pixels by centre to [R_i, R_{i+1}). Divide the sum of
    valid areas with N >= threshold by the sum of all valid areas.
    Discard nonfinite values. Sectors exclude the undefined azimuth at R=0.

    Examples
    --------
    >>> from pynbody.array import SimArray as A
    >>> from pynbodyext.properties import covering_fraction
    >>> result = dict(x_edges=A([0, 1, 3], "kpc"), y_edges=A([0, 1], "kpc"),
    ...               column_density=A([[0], [3]], "cm^-2"), pixel_area=A([[1], [2]], "kpc^2"))
    >>> round(float(covering_fraction(result, 3, [0, 4])["covering_fraction"][0]), 3)
    0.667
    """
    if isinstance(result, Field2D):
        grid = result._require_grid("covering_fraction")
        result = {**_maps.projection_geometry(grid), "column_density": result}
    return _maps.covering_fraction(
        result, threshold, radial_edges, mask=mask, pa_deg=pa_deg, half_angle_deg=half_angle_deg
    )


@dataclass(frozen=True)
class ColumnCoverage(Post[Field2D, dict[str, SimArray]], name="covering_fraction"):
    """Measure annular area coverage from a live or stored column-density field.

    Parameters
    ----------
    threshold : scalar
        Inclusive lower limit, bare in cm^-2.
    radial_edges : array-like
        Increasing radial boundaries in kpc around the origin.
    mask : Boolean array, optional
        True for observed pixels in native bin order.
    pa_deg : float, default 0
        Sector angle from the first axis toward the second, in degrees.
    half_angle_deg : float, default 90
        Half-width of each opposing sector in degrees.

    Returns
    -------
    dict
        Applying to a Field2D yields covered_area and valid_area in kpc² and
        dimensionless covering_fraction per annulus.

    See Also
    --------
    covering_fraction : Apply the same cut to an existing projection.

    Notes
    -----
    Divide the area meeting threshold by the measured area of each selected
    region. A finite zero is a measurement. No observed area gives NaN. Use a
    bin-order mask even when displaying a transposed image.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.gas_maps import ColumnCoverage
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import Field2D
    >>> field = Field2D((x @ y)(sim), SimArray([[1.0], [3.0]], "cm^-2"))
    >>> out = ColumnCoverage(2, [0, 2]).apply(field)
    >>> np.testing.assert_allclose(out["covering_fraction"], [0.5])
    """

    family = "field"
    threshold: Any
    radial_edges: Any
    mask: Any = None
    pa_deg: float = 0.0
    half_angle_deg: float = 90.0

    def __post_init__(self) -> None:
        cut, edges = _maps.coverage_settings(self.threshold, self.radial_edges, self.pa_deg, self.half_angle_deg)
        object.__setattr__(self, "threshold", cut)
        object.__setattr__(self, "radial_edges", tuple(map(float, edges)))
        if self.mask is not None:
            mask = np.asarray(self.mask)
            if mask.ndim != 2 or mask.dtype.kind != "b":
                raise ValueError("mask must be a two-dimensional boolean array in bin order.")
            object.__setattr__(self, "mask", tuple(map(tuple, mask.tolist())))

    def process(self, value: Field2D) -> dict[str, SimArray]:
        """Measure the area fraction meeting the column threshold in each selected annulus or sector."""
        if not isinstance(value, Field2D):
            raise TypeError("ColumnCoverage requires a measured 2-D column field.")
        return covering_fraction(
            value,
            self.threshold,
            self.radial_edges,
            mask=self.mask,
            pa_deg=self.pa_deg,
            half_angle_deg=self.half_angle_deg,
        )
