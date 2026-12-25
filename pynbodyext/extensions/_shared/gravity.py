"""Internal energy budget of an isolated particle selection."""

from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.util import deps
from pynbodyext.util._particle_fields import _physical as _physical, _real_scalar as _real_scalar

_ENERGY = "Msol km^2 s^-2"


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
