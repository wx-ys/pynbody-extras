"""Internal energy budget of an isolated particle selection."""

from typing import Any, Literal

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Param, PropertyBase
from pynbodyext.filters.filt import ValueLike
from pynbodyext.util import deps

__all__ = ["SelfBinding"]

_ENERGY = "Msol km^2 s^-2"


def _real_scalar(value: Any) -> bool:
    return np.isscalar(value) and np.asarray(value).dtype.kind in "iuf"


def _physical(sim: SimSnap, field: str, unit: str) -> np.ndarray:
    """Convert in double precision while the cosmological context is available."""
    array = sim[field]
    scale = array.units.ratio(unit, **sim.conversion_context())
    values = np.asarray(array, dtype=float) * scale
    if not np.isfinite(values).all():
        raise ValueError(f"Particle field {field!r} must be finite.")
    return values


def _thermal_energy(sim: SimSnap, field: str | None) -> float:
    if field is None or not len(sim.gas):
        return 0.0
    gas = sim.gas
    # Deriving internal energy from temperature can invoke an ionization model.
    if field not in gas.keys() and field not in gas.loadable_keys():
        raise KeyError(f"Gas thermal_field {field!r} must be present or loadable.")
    energy = gas[field]
    specific = np.asarray(energy, dtype=float) * energy.units.ratio("km^2 s^-2", **gas.conversion_context())
    if specific.shape != (len(gas),) or not np.isfinite(specific).all() or np.any(specific < 0):
        raise ValueError("thermal_field must supply one finite, nonnegative specific energy per gas particle.")
    return float(np.dot(_physical(gas, "mass", "Msol"), specific))


def _self_potential(sim: SimSnap, mass: np.ndarray, softening: float, params: Any) -> float:
    if np.any(mass == 0):
        positive = mass > 0
        sim, mass = sim[positive], mass[positive]
    # Each unordered pair contributes twice to this mass-weighted sum.
    return 0.5 * float(np.dot(mass, _specific_potential(sim, softening, params)))


def _specific_potential(sim: SimSnap, softening: float, params: Any) -> np.ndarray:
    """Potential in km²/s² on massive particles, excluding self-interactions."""
    pos = sim["pos"]
    pos.units.ratio("kpc", **sim.conversion_context())
    xyz = np.asarray(pos, dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("Particle positions must be finite.")
    if not deps.GRAVITY_NATIVE_AVAILABLE:
        raise ImportError(
            "SelfBinding requires the compiled gravity solver. " + deps.native_unavailable_reason(),
            name=deps.NATIVE_MODULE,
        ) from deps.native_import_error()

    from pynbodyext.gravity import KernelKind, calculate_potential
    from pynbodyext.gravity.base import TreeOptions

    capacity = TreeOptions.leaf_capacity
    if not softening or params.method == "tree":
        # Coincident particles cannot be separated by subdividing a tree node.
        multiplicity = int(np.unique(xyz, axis=0, return_counts=True)[1].max())
        if not softening and multiplicity > 1:
            raise ValueError("Positive softening is required for coincident massive particles.")
        capacity = max(capacity, multiplicity)

    kernel = KernelKind.Plummer if params.kernel == "plummer" else KernelKind.Spline
    phi = calculate_potential(
        sim,
        softening=softening or None,
        kernel=kernel if softening else KernelKind.No,
        method=params.method,
        theta=params.theta,
        threads=params.threads,
        leaf_capacity=capacity,
    )
    return np.asarray(phi)


@PropertyBase.dataclass
class SelfBinding(PropertyBase[dict[str, SimArray | bool]]):
    """Measure the isolated energy budget of the current selection.

    Parameters
    ----------
    method : {"tree", "direct"}
        Tree approximation or direct summation over particle pairs.
    theta : float, default 0.5
        Tree opening angle. Zero gives direct interactions. The maximum
        1/sqrt(3) ensures nodes containing the target are opened.
    softening : float, unit-like or calculator, default 0
        Uniform nonnegative softening length. Numbers use position units.
        Zero requests Newtonian gravity and requires distinct massive particles.
    kernel : {"plummer", "spline"}
        Softening kernel used when the length is positive.
    thermal_field : str or None
        Optional stored gas specific internal energy, e.g. "u". Omit to
        exclude thermal energy. A selection without gas contributes zero.
    threads : int, default 0
        Gravity threads. Zero lets the solver choose.

    Returns
    -------
    dict
        Scalar energies in Msol km²/s² under "potential", "kinetic", "thermal"
        and "total". The "is_bound" flag is true for a strictly negative total.

    Notes
    -----
    The selected particles supply all gravity and define the mass-weighted
    rest frame. External potentials, periodic images and Hubble expansion
    are excluded. Prepare the coordinates and velocities before measurement.
    The sign describes the ensemble as a whole. A near-zero tree estimate
    should be checked by direct summation. The selection must have positive
    total mass. Gravity requires the compiled pynbodyext._native extension.

    Examples
    --------
    >>> budget = SelfBinding(softening="100 pc", thermal_field="u")
    >>> budget(sim)["is_bound"]  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.SelfBinding"

    method: Literal["tree", "direct"] = "tree"
    theta: float = 0.5
    softening: Param[ValueLike] = Param(default=0.0, field_name="pos")
    kernel: Literal["plummer", "spline"] = "plummer"
    thermal_field: str | None = None
    threads: int = 0

    def __post_init__(self) -> None:
        if self.method not in ("tree", "direct"):
            raise ValueError("method must be 'tree' or 'direct'.")
        if self.kernel not in ("plummer", "spline"):
            raise ValueError("kernel must be 'plummer' or 'spline'.")
        if not _real_scalar(self.theta) or not 0 <= self.theta <= 1 / np.sqrt(3):
            raise ValueError("theta must be between 0 and 1/sqrt(3).")
        if isinstance(self.threads, bool) or not isinstance(self.threads, (int, np.integer)) or self.threads < 0:
            raise ValueError("threads must be a nonnegative integer.")
        if self.thermal_field is not None and (
            not isinstance(self.thermal_field, str) or not self.thermal_field.strip()
        ):
            raise ValueError("thermal_field must be a nonempty gas field name.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray | bool]:
        if not len(sim):
            raise ValueError("Cannot measure self-binding of an empty selection.")
        if not _real_scalar(params.softening) or not 0 <= params.softening < np.inf:
            raise ValueError("softening must be a finite nonnegative scalar length.")
        mass = _physical(sim, "mass", "Msol")
        if mass.shape != (len(sim),) or np.any(mass < 0):
            raise ValueError("Each particle must have one nonnegative mass.")
        total_mass = mass.sum()
        if not 0 < total_mass < np.inf:
            raise ValueError("SelfBinding requires finite positive total mass.")

        # Subtract a common velocity before summing to retain small offsets.
        velocity = _physical(sim, "vel", "km s^-1")
        velocity -= velocity[mass.argmax()]
        velocity -= np.einsum("i,ij->j", mass, velocity) / total_mass
        kinetic = 0.5 * float(np.einsum("i,ij,ij->", mass, velocity, velocity))
        thermal = _thermal_energy(sim, params.thermal_field)
        potential = _self_potential(sim, mass, float(params.softening), params)
        total = potential + kinetic + thermal
        if not np.isfinite(total):
            raise ValueError("SelfBinding requires finite energies.")
        return {
            "potential": SimArray(potential, _ENERGY),
            "kinetic": SimArray(kinetic, _ENERGY),
            "thermal": SimArray(thermal, _ENERGY),
            "total": SimArray(total, _ENERGY),
            "is_bound": total < 0.0,
        }
