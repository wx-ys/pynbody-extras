"""Magnetic diagnostics in the active physical frame."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, CalcRuntime, Param, PropertyBase
from pynbodyext.calculate.bins._measurements._radial import _ratio
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.properties._axes import freeze_axis
from pynbodyext.properties._gas import gas_scalar, gas_volume, resolve_shell_params
from pynbodyext.properties.fields import _lengths
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

from .star_formation import _check_names
from .winds import _unit_vector

__all__ = ["MagneticDiagnostics", "CosmicRayPressure", "DiscMagneticField"]

# Gaussian cgs without registering new units or changing the meaning of units.G.
_GAUSS = "g^1/2 cm^-1/2 s^-1"
_TO_GAUSS = {"G": 1.0, "mG": 1e-3, "uG": 1e-6, "nG": 1e-9, "T": 1e4}
_PROJECTION_TOL = 32 * np.finfo(float).eps


def _vector(sim: SimSnap, field: str, unit: str, *, magnetic_unit: str | None = None) -> np.ndarray:
    """Read a physical three-vector, requiring a scale for raw magnetic data."""
    with sim.lazy_derive_off:
        array = sim[field]
    if array.shape != (len(sim), 3) or np.asarray(array).dtype.kind not in "iuf":
        raise ValueError(f"{field} must contain one real three-vector per particle.")
    scale = 1.0
    if magnetic_unit is not None:
        if magnetic_unit not in _TO_GAUSS or (units.has_unit(array) and not array.units.is_dimensionless()):
            raise ValueError("Use magnetic_unit G, mG, uG, nG or T only with raw magnetic fields.")
        scale = _TO_GAUSS[magnetic_unit]
        unit = "1"
    elif unit == _GAUSS and (not units.has_unit(array) or array.units.is_dimensionless()):
        raise ValueError("Raw magnetic fields require an explicit magnetic_unit.")
    if units.has_unit(array) or unit != "1":
        scale *= array.units.ratio(unit, **sim.conversion_context())
    values = np.asarray(array, dtype=float) * scale
    if not np.isfinite(values).all():
        raise ValueError(f"{field} must be finite.")
    return values


@PropertyBase.dataclass
class MagneticDiagnostics(PropertyBase[dict[str, SimArray]]):
    """Compute gas magnetic pressure, plasma beta, Alfvén speed and Mach number.

    Parameters
    ----------
    magnetic_field : str, default B
        Physical magnetic vector field with shape (N, 3).
    pressure_field : str, keyword-only, default p
        Thermal pressure field in physical units.
    magnetic_unit : str, keyword-only, optional
        Unit for raw magnetic components.

    Returns
    -------
    dict
        ``.run(sim).value`` contains magnetic_pressure (erg/cm³), plasma_beta,
        alfven_speed (km/s) and alfven_mach per gas element.

    See Also
    --------
    DiscMagneticField : Resolve field geometry in the disc frame.

    Notes
    -----
    For field magnitude B, use B²/(8 pi) for pressure, thermal pressure
    divided by magnetic pressure for beta and B/sqrt(4 pi rho) for the
    Alfvén speed. Mach is the current speed divided by this speed.
    Use positive gas density and a physical Gaussian cgs field or specify
    G, mG, uG, nG or T for raw data. Remove code and cosmological scalings
    first. Zero fields leave both ratios undefined (NaN).

    Examples
    --------
    Use gas with rho, vel, thermal pressure p and a raw B vector of magnitude one
    microgauss.

    >>> from pynbodyext.properties import MagneticDiagnostics
    >>> import numpy as np
    >>> out = MagneticDiagnostics(magnetic_unit="uG")(gas)
    >>> assert np.allclose(out["magnetic_pressure"] * 8 * np.pi, 1e-12, atol=0)
    """

    signature_name = "pynbodyext.properties.MagneticDiagnostics"

    magnetic_field: str = Param.static(default="B")
    pressure_field: str = Param.static(default="p", kw_only=True)
    magnetic_unit: str | None = Param.static(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Derive magnetic pressure, plasma beta, Alfvén speed and Alfvén Mach number for each gas element."""
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring magnetic fields.")
        field = _vector(sim, params.magnetic_field, _GAUSS, magnetic_unit=params.magnetic_unit)
        thermal = gas_scalar(sim, params.pressure_field, "erg cm^-3")
        density = gas_scalar(sim, "rho", "g cm^-3", positive=True)
        speed = np.linalg.norm(_vector(sim, "vel", "km s^-1"), axis=1)
        pressure = np.einsum("ij,ij->i", field, field) / (8 * np.pi)
        alfven = np.sqrt(2 * pressure / density) / 1e5
        beta = np.divide(thermal, pressure, where=pressure > 0, out=np.full(len(sim), np.nan))
        mach = np.divide(speed, alfven, where=alfven > 0, out=np.full(len(sim), np.nan))
        return {
            "magnetic_pressure": SimArray(pressure, "erg cm^-3"),
            "plasma_beta": SimArray(beta, "1"),
            "alfven_speed": SimArray(alfven, "km s^-1"),
            "alfven_mach": SimArray(mach, "1"),
        }


@PropertyBase.dataclass
class CosmicRayPressure(PropertyBase[dict[str, Any]]):
    """Convert a supplied cosmic ray energy per gas mass to energy density and pressure.

    Parameters
    ----------
    specific_energy_field : str
        Cosmic ray energy per unit gas mass.
    gamma : float, keyword-only, default 1.3333333333333333
        Adiabatic index greater than one.

    Returns
    -------
    dict
        ``.run(sim).value`` contains energy_density and pressure in erg/cm³ per gas
        element.

    See Also
    --------
    MagneticDiagnostics : Compare magnetic and thermal pressure.

    Notes
    -----
    Select gas. The polytropic equation of state is P = (gamma - 1) rho u,
    with gamma = 4/3 for an ultrarelativistic population by default.

    Examples
    --------
    Given a positive gas density, provide a separate illustrative cosmic ray energy
    field.

    >>> from pynbodyext.properties import CosmicRayPressure
    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> gas["cr"] = SimArray(np.ones(len(gas)), "erg g^-1")
    >>> out = CosmicRayPressure("cr")(gas)
    >>> assert np.allclose(out["pressure"] / out["energy_density"], 1 / 3)
    """

    signature_name = "pynbodyext.properties.CosmicRayPressure"
    specific_energy_field: str = Param.static()
    gamma: float = Param.static(default=4 / 3, kw_only=True)

    def __post_init__(self) -> None:
        _check_names(self.specific_energy_field)
        if _scalar(self.gamma, "1", "gamma") <= 1:
            raise ValueError("gamma must exceed one.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Convert gas density and specific cosmic ray energy to energy density and pressure."""
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring cosmic ray pressure.")
        rho = gas_scalar(sim, "rho", "g cm^-3", positive=True)
        energy = gas_scalar(sim, params.specific_energy_field, "erg g^-1") * rho
        gamma = _scalar(params.gamma, "1", "gamma")
        return {
            "gamma": gamma,
            "specific_energy_field": params.specific_energy_field,
            "energy_density": SimArray(energy, "erg cm^-3"),
            "pressure": SimArray((gamma - 1) * energy, "erg cm^-3"),
        }


def _field_summary(group: np.ndarray, size: int, volume: np.ndarray, components: np.ndarray) -> dict[str, Any]:
    def total(value: np.ndarray) -> np.ndarray:
        return np.bincount(group, weights=volume * value, minlength=size).astype(float, copy=False)

    radial, azimuthal, vertical = components.T
    vol = total(np.ones(len(group)))
    toroidal = total(azimuthal**2)
    poloidal = total(radial**2 + vertical**2)
    signed = total(azimuthal)
    signed[np.abs(signed) <= _PROJECTION_TOL * total(np.abs(azimuthal))] = 0
    return {
        "volume": SimArray(vol, "cm^3"),
        "mean_azimuthal_field": SimArray(_ratio(signed, vol), _GAUSS),
        "toroidal_fraction": SimArray(_ratio(toroidal, toroidal + poloidal), "1"),
        "poloidal_fraction": SimArray(_ratio(poloidal, toroidal + poloidal), "1"),
    }


def _precision(array: Any) -> float:
    dtype = array.dtype
    return max(_PROJECTION_TOL, 4 * float(np.finfo(dtype).eps)) if dtype.kind == "f" else _PROJECTION_TOL


def _disc_components(
    displacement: np.ndarray, axis: np.ndarray, field: np.ndarray, position_tol: float, field_tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # n x x has the desired orientation and length R. Guard projections
    # of exactly axial points after rotations in floating point.
    tangent = np.cross(axis, displacement)
    radius = np.linalg.norm(tangent, axis=1)
    valid = radius > position_tol * np.linalg.norm(displacement, axis=1)
    tangent = np.divide(tangent, radius[:, None], out=np.full_like(tangent, np.nan), where=valid[:, None])
    radial = np.einsum("ij,ij->i", field, np.cross(tangent, axis))
    azimuthal = np.einsum("ij,ij->i", field, tangent)
    vertical = field @ axis
    # A rotated vertical field can otherwise acquire spurious sign changes.
    floor = field_tol * np.linalg.norm(field, axis=1)
    radial[np.abs(radial) <= floor] = 0
    azimuthal[np.abs(azimuthal) <= floor] = 0
    pitch = np.arctan2(radial, azimuthal)
    pitch = (pitch + np.pi / 2) % np.pi - np.pi / 2
    pitch[(radial == 0) & (azimuthal == 0)] = np.nan
    return radius, valid, np.column_stack([radial, azimuthal, vertical]), pitch


@PropertyBase.dataclass
class DiscMagneticField(PropertyBase[dict[str, Any]]):
    """Resolve a supplied magnetic field in a right-handed disc frame.

    Parameters
    ----------
    normal : array-like
        Nonzero disc normal with three components.
    center : array-like
        Origin vector in physical kpc.
    radial_edges : sequence or calculator, keyword-only, optional
        Increasing nonnegative shell edges in position units or labelled lengths.
    magnetic_field : str, keyword-only, default B
        Physical magnetic vector field with shape (N, 3).
    magnetic_unit : str, keyword-only, optional
        Unit for raw magnetic components.

    Returns
    -------
    dict
        ``.run(sim).value`` contains per-row field components in gauss, pitch_angle
        in radians, global energy fractions and an optional profile.

    See Also
    --------
    MagneticDiagnostics : Measure local plasma beta and Alfvén speed.

    Notes
    -----
    Centre in physical kpc, with explicit normal and the magnetic units
    accepted by MagneticDiagnostics. The basis has e_phi = normal x e_R.
    Pitch is atan2(B_R, B_phi) modulo pi in [-pi/2, pi/2), undefined
    without an in-plane component. On the axis only B_z is defined.

    Gas volume is mass / density. The toroidal and poloidal fractions
    partition the volume integral of B^2 on rows with a defined basis.
    Both are NaN for zero energy. Optional radial_edges define half-open
    cylindrical annuli in position units. A reversal indicates opposite
    signs of volume-averaged B_phi in two adjacent populated rings.
    A zero mean or empty ring never registers a reversal. Treat projections
    below four input epsilons relative to vector length as roundoff, with
    a minimum of 32 double precision epsilons also used for signed sums.

    Examples
    --------
    Use gas with mass, density and a raw microgauss field parallel to z, including
    off-axis gas.

    >>> from pynbodyext.properties import DiscMagneticField
    >>> import numpy as np
    >>> model = DiscMagneticField([0, 0, 1], [0, 0, 0], magnetic_unit="uG")
    >>> assert np.isclose(model(gas)["poloidal_fraction"], 1)
    """

    signature_name = "pynbodyext.properties.DiscMagneticField"
    normal: Any = Param.static()
    center: Any = Param.static()
    radial_edges: Param[Any] = Param(default=None, field_name="pos", kw_only=True)
    magnetic_field: str = Param.static(default="B", kw_only=True)
    magnetic_unit: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _check_names(self.magnetic_field)
        freeze_axis(self, "radial_edges")
        center = _lengths(self.center)
        if center.shape != (3,) or np.ma.is_masked(self.center) or np.ma.is_masked(self.normal):
            raise ValueError("Supply a finite center and disc normal as three-vectors.")
        normal = self.normal.in_units("1") if units.has_unit(self.normal) else self.normal
        _unit_vector(normal)
        self.normal = tuple(map(float, normal))
        self.center = tuple(map(float, center))
        record_init_value(self, "normal", self.normal)
        record_init_value(self, "center", self.center)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve the magnetic profile's radial edges in the active position units."""
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Resolve magnetic components and pitch angles in the disc frame and estimate magnetic energy fractions."""
        volume = gas_volume(sim)
        field = _vector(sim, params.magnetic_field, _GAUSS, magnetic_unit=params.magnetic_unit)
        displacement = _vector(sim, "pos", "kpc") - params.center
        normal = _unit_vector(params.normal)
        radius, valid, components, pitch = _disc_components(
            displacement, normal, field, _precision(sim["pos"]), _precision(sim[params.magnetic_field])
        )
        summary = _field_summary(np.zeros(valid.sum(), dtype=np.intp), 1, volume[valid], components[valid])
        result = {
            "normal": normal,
            "center": SimArray(params.center, "kpc"),
            "radius": SimArray(radius, "kpc"),
            "axis_valid": valid,
            "radial_field": SimArray(components[:, 0], _GAUSS),
            "azimuthal_field": SimArray(components[:, 1], _GAUSS),
            "vertical_field": SimArray(components[:, 2], _GAUSS),
            "pitch_angle": SimArray(pitch, "rad"),
            **{k: v.reshape(()) for k, v in summary.items()},
        }
        if params.radial_edges is not None:
            edges = _boundaries(params.radial_edges, "radial_edges") * sim["pos"].units.ratio(
                "kpc", **sim.conversion_context()
            )
            if len(edges) < 2 or edges[0] < 0:
                raise ValueError("Supply at least two nonnegative radial_edges.")
            axis = BinAxis("rxy", "rxy", edges[:-1], edges[1:], include_rightmost=False)
            group, inside = axis.assign(radius)
            rows = valid & inside
            profile = _field_summary(group[rows], axis.nbins, volume[rows], components[rows])
            mean = np.asarray(profile["mean_azimuthal_field"])
            profile["radial_edges"] = SimArray(edges, "kpc")
            profile["reversal"] = ((mean[1:] > 0) & (mean[:-1] < 0)) | ((mean[1:] < 0) & (mean[:-1] > 0))
            result["profile"] = profile
        return result
