"""Generating-function estimates and independent spectral checks on stored orbits."""

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.actions import orbital_actions, validate_toy
from pynbodyext.analysis.frequencies import frequency_map, meridional_resonance, orbit_samples, track_quality
from pynbodyext.analysis.orbits import OrbitTrack
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels import action_fit
from pynbodyext.kernels.orbit_units import ENERGY, FREQUENCY, KPC_PER_MYR, MOMENTUM, physical
from pynbodyext.kernels.spherical_actions import Coordinates
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["OrbitActionFit", "fit_orbit_actions"]


class OrbitActionFit(Measurement):
    """Time-series fit of a regular axisymmetric torus.

    Attributes
    ----------
    actions, angles, frequencies : SimArray
        (N, 3) signed action convention as in orbital_actions, phases in
        radians at the first saved sample and frequencies in km/s/kpc.
    valid, reason : ndarray
        Accepted rows and index into reasons. Failed fits have no fitted constants.
    potential_quality, in_sample_bounds : dict, ndarray, optional
        Decision for the integrated field and coverage per track. An adaptive
        toy contributes toy_potential_quality and toy_in_sample_bounds separately.
    modes, coefficients, derivatives : ndarray
        (K, 2) radial and vertical integers, (N, K) generating amplitudes
        in kpc km/s and (N, K, 3) action derivatives.
    cycles, max_phase_step : ndarray
        Per-orbit span in turns and maximum step in radians per mode.
    toy_phase_step : SimArray
        Largest absolute natural toy frequency per coordinate times the
        output spacing, in radians. Shape (N, 3).
    action_rms, angle_rms, condition : array
        Residuals in action units and radians and the larger scaled design
        condition number. Missing when coverage failed before fitting.
    spectrum : FrequencyMap or None
        Independent dominant lines and half-window drift on request.

    See Also
    --------
    fit_orbit_actions : Estimate a generating function from a trajectory.
    OrbitFrequencies : Compare lines from a finite time interval.

    Notes
    -----
    No fit certifies that a trajectory fills a torus. Examine changes
    with output cadence, integration time, harmonic order and toy field.

    Examples
    --------
    >>> from pynbodyext.properties import fit_orbit_actions, isochrone_potential
    >>> m = isochrone_potential(1e11, 2)
    >>> track = m.integrate([5, 0, 1], [10, 120, 20], dt=1, steps=64)
    >>> assert not fit_orbit_actions(track).valid[0]
    """

    if TYPE_CHECKING:
        actions: SimArray
        angles: SimArray
        frequencies: SimArray
        valid: np.ndarray
        reason: np.ndarray


def fit_options(
    max_order: int, min_cycles: float, max_drift: float, max_residual: float, spectrum: bool
) -> tuple[int, float, float, float]:
    """Validate the meridional harmonic set and acceptance tolerances."""
    order = as_integer(max_order, "max_order", 2)
    cycles = scalar_in_units(min_cycles, None, "min_cycles")
    drift = scalar_in_units(max_drift, None, "max_drift")
    limit = scalar_in_units(max_residual, None, "max_residual")
    if order > 16 or cycles < 1 or not 0 < drift < 1 or not 0 < limit < 1 or not isinstance(spectrum, bool):
        raise ValueError("Use max_order in [2,16], min_cycles >= 1, tolerances in (0,1) and Boolean spectrum.")
    return order, cycles, drift, limit


def orbit_drift(track: OrbitTrack, p: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale energy by kinetic energy to avoid dependence on the potential zero."""
    energy = physical(track["energy"], ENERGY, "energy")
    if energy.shape != p.shape[:2]:
        raise ValueError("Supply a recorded energy per sample and trajectory.")
    lz = np.cross(p, v)[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        change = np.ptp(energy, axis=0) / np.mean(np.sum(v * v, axis=2), axis=0)
        # A meridional orbit can have identically zero Lz without any torque.
        peak = np.max(np.abs(lz), axis=0)
        torque = np.divide(np.ptp(lz, axis=0), peak, out=np.zeros_like(peak), where=peak > 0)
    return np.where(np.isfinite(change), change, np.inf), np.where(np.isfinite(torque), torque, np.inf)


def fit_orbit_actions(
    track: OrbitTrack,
    *,
    toy: PotentialModel | None = None,
    max_order: int = 4,
    min_cycles: float = 1.0,
    max_drift: float = 1e-4,
    max_residual: float = 0.05,
    spectrum: bool = False,
) -> OrbitActionFit:
    """Fit a truncated generating function to uniformly sampled inertial orbits.

    Parameters
    ----------
    track : OrbitTrack
        Static axisymmetric field about z, at least 32 samples with velocities.
    toy : PotentialModel, optional
        Spherical or exactly separable oblate model covering every phase
        point. By default use a separable oscillator with virial frequency
        estimates for each orbit. Only a single spherical isochrone scale
        avoids quadrature for a supplied model.
    max_order : int, default 4
        Maximum sum of absolute meridional indices, between 2 and 16.
    min_cycles : float, default 1
        Minimum span in turns of every included phase combination.
    max_drift : float, default 1e-4
        Upper bound on peak-to-peak energy and Lz changes scaled by the
        mean squared speed and maximum absolute Lz respectively.
    max_residual : float, default 0.05
        Maximum RMS phase residual in radians and action residual relative
        to the norm of the fitted radial and vertical actions.
    spectrum : bool, default False
        Measure the independent cylindrical lines and Cartesian drift.

    Returns
    -------
    OrbitActionFit
        Fitted constants and separate conservation, sampling and fit diagnostics.

    See Also
    --------
    orbital_actions : Estimate coordinates at individual phase points.
    frequency_map : Inspect finite-window lines from the same time samples.

    Notes
    -----
    Solve for the common cosine amplitudes of both toy actions and for
    linear true phase advances plus sine corrections. Use reflection
    symmetry and constant signed Lz. Reject singular toy phases, unresolved
    modes and poorly conditioned systems. Reject a nominal fundamental
    toy advance of at least pi per sample even if the unwrapped phases
    look smooth. This conservative screen can reject a mismatched toy
    and can miss aliasing in the true motion. Repeat at a smaller stride.

    References
    ----------
    Sanders & Binney (2014), MNRAS 441, 3284, sections 2 and 3.

    Examples
    --------
    >>> from pynbodyext.properties import fit_orbit_actions, isochrone_potential
    >>> m = isochrone_potential(1e11, 2)
    >>> t = m.integrate([5, 0, 1], [30, 115, 40], dt=1, steps=1000, method="yoshida4")
    >>> assert fit_orbit_actions(t, toy=m).actions.shape == (1, 3)
    """
    max_order, min_cycles, max_drift, max_residual = fit_options(
        max_order, min_cycles, max_drift, max_residual, spectrum
    )
    if not isinstance(track, OrbitTrack):
        raise TypeError("Supply an OrbitTrack including energy and velocities.")
    time, p, v, _, speed, _ = orbit_samples(track, "inertial", True, 0.0)
    assert v is not None
    if speed != 0:
        raise ValueError("Generating functions require a static reference field.")
    harmonics = action_fit.modes(max_order)
    if len(harmonics) + 2 >= len(time):
        raise ValueError("Reduce max_order or provide more independent time samples.")
    change, torque = orbit_drift(track, p, v)
    quality = track_quality(track, p.shape[1])
    parameters = None
    if toy is None:
        coordinates, scales = action_fit.harmonic_toy(p, v)
        parameters = SimArray(scales, FREQUENCY)
    else:
        validate_toy(toy)
        result = orbital_actions(toy, p.reshape(-1, 3), v.reshape(-1, 3))
        if "potential_quality" in result:
            quality.update(
                toy_potential_quality=result["potential_quality"],
                toy_in_sample_bounds=result["in_sample_bounds"].reshape(p.shape[:2]).all(axis=0),
            )
        coordinates = Coordinates(
            *(np.asarray(result[k]).reshape(p.shape) for k in ("actions", "angles", "frequencies"))
        )
    data: dict[str, Any] = dict(
        action_fit.recover(
            coordinates, time * KPC_PER_MYR, harmonics, np.maximum(change, torque), min_cycles, max_drift, max_residual
        )
    )
    relation, residual = meridional_resonance(data["frequencies"])
    lines = frequency_map(track, frame="inertial", cylindrical=True) if spectrum else None
    for name, unit in (
        ("actions", MOMENTUM),
        ("coefficients", MOMENTUM),
        ("action_rms", MOMENTUM),
        ("angles", "rad"),
        ("angle_rms", "rad"),
        ("frequencies", FREQUENCY),
        ("max_phase_step", "rad"),
        ("toy_phase_step", "rad"),
    ):
        data[name] = SimArray(data[name], unit)
    return OrbitActionFit(
        **data,
        **quality,
        modes=harmonics,
        energy_drift=change,
        lz_drift=torque,
        reasons=action_fit.REASONS,
        toy_frequencies=parameters,
        toy=deepcopy(toy),
        spectrum=lines,
        relation=relation,
        resonance_residual=residual,
        near_resonance=residual <= 0.01,
        start=track["time"][:1].copy(),
        max_order=max_order,
        max_drift=max_drift,
        min_cycles=min_cycles,
        max_residual=max_residual,
    )
