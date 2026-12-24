"""Iterative removal of unbound particles from an isolated candidate."""

from typing import Any, Literal

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Param, PropertyBase
from pynbodyext.calculate.bins._measurements._radial import _physical, _real_scalar
from pynbodyext.filters.filt import ValueLike
from pynbodyext.properties._gas import gas_scalar
from pynbodyext.util._integers import is_integer

from .binding import SelfBinding, _specific_potential

__all__ = ["IterativeUnbinding"]


@PropertyBase.dataclass
class IterativeUnbinding(PropertyBase[dict[str, Any]]):
    """Remove particles with nonnegative specific energy simultaneously.

    Parameters
    ----------
    method : {"tree", "direct"}, default tree
        Approximate gravity by a tree or sum all pairs.
    theta : float, default 0.5
        Tree opening parameter, at most 1/sqrt(3).
    softening : length or calculator, default 0.0
        Uniform length in position units. Zero requires distinct massive particles.
    kernel : {"plummer", "spline"}, default plummer
        Gravity kernel for positive softening.
    thermal_field : str, optional
        Stored gas specific internal energy field.
    threads : int, default 0
        Gravity worker count. Zero allows automatic selection.
    max_iterations : int, keyword-only, default 100
        Maximum passes before reporting incomplete convergence.

    Returns
    -------
    dict
        ``.run(sim).value`` contains bound and removed_at per input row, last
        specific_energy in km²/s² and scalar iterations and converged.

    See Also
    --------
    SelfBinding : Check the energy of the full input ensemble.

    Notes
    -----
    Each pass recomputes the mass-weighted bulk velocity and isolated
    self-potential from retained particles. Each particle contributes its
    full potential plus half the squared relative speed and, optionally,
    a supplied gas specific internal energy. Gravity, softening and frame
    conventions match SelfBinding. Include neither external potentials nor
    periodic images. Prepare a contiguous physical system before measuring.

    Results follow the input order. bound is the current membership mask.
    specific_energy in km²/s² records the last test for each particle,
    including its removal pass if ejected. removed_at is one-based, zero
    for survivors, -1 for ignored zero-mass tracers (NaN energy). iterations
    counts passes. Only converged results reached an unchanged set or lost
    all members. Removed members never re-enter. Check marginal tree results
    by direct summation. Requires the compiled gravity solver.

    Examples
    --------
    With the gravity extension, use four moving stars with distinct positions.

    >>> from pynbodyext.properties import IterativeUnbinding
    >>> out = IterativeUnbinding(method="direct")(stars)
    >>> assert out["converged"] and out["iterations"] <= 4
    """

    signature_name = "pynbodyext.properties.IterativeUnbinding"

    method: Literal["tree", "direct"] = "tree"
    theta: float = 0.5
    softening: Param[ValueLike] = Param(default=0.0, field_name="pos")
    kernel: Literal["plummer", "spline"] = "plummer"
    thermal_field: str | None = None
    threads: int = 0
    max_iterations: int = Param.static(default=100, kw_only=True)

    def __post_init__(self) -> None:
        SelfBinding(
            method=self.method,
            theta=self.theta,
            kernel=self.kernel,
            thermal_field=self.thermal_field,
            threads=self.threads,
        )
        if not is_integer(self.max_iterations, 1):
            raise ValueError("max_iterations must be a positive integer.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Iteratively remove all particles with nonnegative specific energy from the current bound candidate."""
        if not _real_scalar(params.softening) or not 0 <= params.softening < np.inf:
            raise ValueError("softening must be a finite nonnegative scalar length.")
        mass = gas_scalar(sim, "mass", "Msol")
        if not 0 < mass.sum() < np.inf:
            raise ValueError("The candidate must have finite positive total mass.")
        velocity = _physical(sim, "vel", "km s^-1")
        thermal = np.zeros(len(sim))
        if params.thermal_field is not None and len(sim.gas):
            gas = sim.gas
            thermal[gas.get_index_list(sim)] = gas_scalar(gas, params.thermal_field, "km^2 s^-2")
        energy = np.full(len(sim), np.nan)
        bound = mass > 0
        removed = np.where(bound, 0, -1)
        converged = False
        for iteration in range(1, params.max_iterations + 1):
            index = np.flatnonzero(bound)
            weights = mass[index]
            dv = velocity[index]
            dv -= dv[weights.argmax()]
            dv -= np.average(dv, axis=0, weights=weights)
            potential = _specific_potential(sim[index], float(params.softening), params)
            specific = potential + 0.5 * np.einsum("ij,ij->i", dv, dv) + thermal[index]
            if not np.isfinite(specific).all():
                raise ValueError("Particle specific energies must be finite.")
            energy[index] = specific
            eject = index[specific >= 0]
            bound[eject] = False
            removed[eject] = iteration
            if not eject.size or not bound.any():
                converged = True
                break
        return {
            "bound": bound,
            "specific_energy": SimArray(energy, "km^2 s^-2"),
            "removed_at": removed,
            "iterations": iteration,
            "converged": converged,
            "bound_mass": SimArray(mass[bound].sum(), "Msol"),
        }
