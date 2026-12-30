"""Fixed physical control volumes with independently missing Eulerian virial terms."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.gas import GAUSS
from pynbodyext.kernels.orbit_units import SPEED, physical
from pynbodyext.kernels.virial import ENERGY, MAGNETIC_PRESSURE, PRESSURE, RATE, frobenius, moment

from .virial import VirialResult

__all__ = ["eulerian_virial"]


def _quantity(value: Any, unit: str, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if not units.has_unit(value):
        raise ValueError(f"Supply physical units for {name}.")
    x = physical(value, unit, name)
    if x.shape != shape:
        raise ValueError(f"Expected {name} with shape {shape}.")
    return x


def _stress(
    terms: Measurement,
    missing: Measurement,
    count: int,
    volume: Any,
    pressure: Any,
    integrated_pressure: Any,
    magnetic_field: Any,
    magnetized: bool,
) -> SimArray | None:
    """Integrate minus the Cauchy stress, retaining positive perpendicular support."""
    cells = None
    if volume is not None:
        cells = _quantity(volume, "kpc^3", "volume", (count,))
        if (cells <= 0).any():
            raise ValueError("Require a positive volume for each cell.")
    if pressure is not None and integrated_pressure is not None:
        raise ValueError("Use either cell pressure or its volume integral to avoid double counting.")
    if integrated_pressure is not None:
        integral = _quantity(integrated_pressure, ENERGY, "integrated_pressure", ())
    elif pressure is not None and cells is not None:
        p = _quantity(pressure, PRESSURE, "pressure", (count,))
        if (p < 0).any():
            raise ValueError("Thermal pressure must be nonnegative.")
        integral = p @ cells
    else:
        integral = None
        missing["pressure_volume"] = "Need cell pressures and volumes or integrated_pressure."
    if integral is not None:
        if integral < 0:
            raise ValueError("Integrated thermal pressure must be nonnegative.")
        terms["pressure_volume"] = SimArray(integral * np.eye(3), ENERGY)
    if magnetized:
        if magnetic_field is None or cells is None:
            missing["magnetic_volume"] = "Need Gaussian magnetic fields and cell volumes."
        else:
            b = _quantity(magnetic_field, GAUSS, "magnetic_field", (count, 3))
            matrix = moment(b, b, cells) * MAGNETIC_PRESSURE
            terms["magnetic_volume"] = SimArray(0.5 * np.trace(matrix) * np.eye(3) - matrix, ENERGY)
    elif magnetic_field is not None:
        raise ValueError("An unmagnetized budget cannot include magnetic fields.")
    return None if cells is None else SimArray(cells.sum(), "kpc^3")


def _boundary(
    surface: Mapping[str, Any] | None, terms: Measurement, missing: Measurement, center: SimArray, magnetized: bool
) -> SimArray | None:
    """Keep measured partial terms, but use only a fully supported inertia flux."""
    required = ["advection", "pressure_surface"]
    if magnetized:
        required.append("magnetic_surface")
    if surface is None:
        for name in required:
            missing[name] = "No boundary data."
        return None
    if not isinstance(surface, Mapping) or "mesh_id" not in surface:
        raise ValueError("Supply the result of virial_surface for the fixed boundary.")
    origin = _quantity(surface["center"], "kpc", "boundary center", (3,))
    if not np.array_equal(origin, center.in_units("kpc")):
        raise ValueError("Boundary and volume must use the same center.")
    if not magnetized and "magnetic_surface" in surface["coverage"]:
        raise ValueError("Remove boundary magnetic fields for an unmagnetized budget.")
    if not surface["closed"] or not surface["outward"]:
        missing["boundary"] = "Need a closed outward boundary."
    for name in required:
        if name in surface["terms"]:
            value = _quantity(surface["terms"][name], ENERGY, name, (3, 3))
            terms[name] = SimArray(value.copy(), ENERGY)
        if name not in terms or not np.all(surface["coverage"][name]["valid"]):
            missing[name] = surface["missing"].get(name, "Insufficient boundary data.")
    if "advection" in missing or "boundary" in missing:
        return None
    flux = _quantity(surface["inertia_flux"], RATE, "inertia_flux", (3, 3))
    return SimArray(flux.copy(), RATE)


def eulerian_virial(
    gravity: VirialResult,
    *,
    volume: Any = None,
    pressure: Any = None,
    integrated_pressure: Any = None,
    magnetic_field: Any = None,
    boundary: Mapping[str, Any] | None = None,
    feedback: Any = None,
    no_feedback: bool = False,
    magnetized: bool = True,
    mass_conserved: bool = False,
    gravity_only: bool = False,
) -> Measurement:
    """Assemble gas virial terms for a stationary physical control volume.

    Parameters
    ----------
    gravity : VirialResult
        Gas cells inside the region, evaluated in a fixed inertial frame with
        zero observer velocity. Include only gravity in the acceleration.
    volume, pressure, magnetic_field : array-like, optional
        Per-cell positive volumes, thermal pressures and Gaussian magnetic
        vectors in target order, with physical units. Cell-centre quadrature
        treats whole cells as inside or outside the selected region.
    integrated_pressure : scalar, optional
        Unit-bearing integral of thermal pressure over the region. Mutually
        exclusive with pressure. Can be evaluated without density from
        (gamma - 1) times total internal energy for an ideal gas.
    boundary : mapping, optional
        A virial_surface measurement on the same region and fixed axes.
    feedback : array-like, optional
        Symmetric (3, 3) force moment in energy units from independently
        measured additional forces. Exclude gravity and resolved stresses.
    no_feedback : bool, default False
        Explicitly assert that no additional force term is needed.
    magnetized : bool, default True
        Set False only for nonmagnetic fluids.
    mass_conserved : bool, default False
        Confirm a source-free continuity equation, allowing boundary flow.
        Mass conversion inside the region would require additional terms.
    gravity_only : bool, default False
        Required confirmation for directly supplied accelerations, to avoid
        counting pressure or magnetic forces a second time.

    Returns
    -------
    Measurement
        I and, where supported, I_dot in the fixed volume, signed terms,
        partial_rhs in Msol (km/s)², cell and boundary volumes, and missing
        reasons. A single snapshot always lacks the inertia flux derivative.

    See Also
    --------
    eulerian_history : Measure the time terms on a fixed mesh.
    GasVirial : Read cell fields from a live simulation.

    Notes
    -----
    For outward inertia flux Phi, I_dot equals the material rate minus
    Phi when the continuity equation has no sources. The right hand side
    of I_ddot/2 adds minus the volume integral of stress, the moment of
    surface traction, negative momentum advection and minus Phi_dot/2.
    Partial area integrals remain partial. The user must match the cell
    selection to the boundary and verify the force model and resolution.

    Examples
    --------
    Given a gravity-only inertial measurement of a nonmagnetic gas,

    >>> from pynbodyext.properties import eulerian_virial
    >>> budget = eulerian_virial(gravity, magnetized=False)
    >>> assert "flux_derivative" in budget.missing
    """
    if (
        not isinstance(gravity, VirialResult)
        or gravity.frame != "inertial"
        or np.any(_quantity(gravity.frame_velocity, SPEED, "frame_velocity", (3,)))
        or gravity.gravity.get("box_size") is not None
    ):
        raise ValueError("Use an unwrapped, fixed inertial frame with zero boost for a control volume.")
    for name, flag in (
        ("magnetized", magnetized),
        ("no_feedback", no_feedback),
        ("mass_conserved", mass_conserved),
        ("gravity_only", gravity_only),
    ):
        if not isinstance(flag, bool):
            raise ValueError(f"{name} must be Boolean.")
    if gravity.gravity["method"] == "supplied" and not gravity_only:
        raise ValueError("Confirm gravity_only=True for supplied forces after excluding hydrodynamic acceleration.")
    if feedback is not None and no_feedback:
        raise ValueError("Supply a feedback moment or declare no_feedback, never both.")
    terms = Measurement(kinetic=2 * gravity.K, gravity=gravity.W_total)
    missing = Measurement(flux_derivative="Need consecutive surface measurements.")
    if feedback is not None:
        extra = _quantity(feedback, ENERGY, "feedback", (3, 3))
        if not np.allclose(extra, extra.T, rtol=1e-12, atol=0):
            raise ValueError("The feedback force moment must be symmetric.")
        terms["feedback"] = SimArray(extra.copy(), ENERGY)
    elif not no_feedback:
        missing["feedback"] = "Unknown additional forces."
    cell_volume = _stress(
        terms, missing, gravity.count, volume, pressure, integrated_pressure, magnetic_field, magnetized
    )
    flux = _boundary(boundary, terms, missing, gravity.center, magnetized)
    if not mass_conserved:
        missing["mass_sources"] = "Source-free continuity not confirmed."
    if flux is None:
        missing["inertia_flux"] = "Need advection over the complete closed boundary."
    rate = SimArray(np.full((3, 3), np.nan), RATE)
    if flux is not None and mass_conserved:
        rate = gravity.I_dot - flux
    ratio = np.nan
    if cell_volume is not None and boundary is not None and boundary["volume"] is not None:
        ratio = float(cell_volume) / float(boundary["volume"].in_units("kpc^3"))
    partial = np.sum([np.asarray(v.in_units(ENERGY)) for v in terms.values()], axis=0)
    if not np.isfinite(partial).all():
        raise ValueError("Non-finite Eulerian virial terms.")
    scale = float(gravity.scale.in_units(ENERGY)) + sum(
        float(frobenius(v)) for k, v in terms.items() if k not in ("kinetic", "gravity")
    )
    return Measurement(
        kind="eulerian",
        particles=gravity,
        I=gravity.I,
        I_dot=rate,
        inertia_flux=flux,
        boundary=boundary,
        magnetized=magnetized,
        mass_conserved=mass_conserved,
        no_feedback=no_feedback,
        cell_volume=cell_volume,
        volume_ratio=ratio,
        terms=terms,
        missing=missing,
        partial_rhs=SimArray(partial, ENERGY),
        scale=SimArray(scale, ENERGY),
    )
