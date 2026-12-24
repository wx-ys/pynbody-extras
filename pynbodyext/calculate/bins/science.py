"""Scientific measurements registered on the standard bin query service.

Particle membership and the numerical group cache belong to one live grid.
Only the public columns actually requested need to enter its archive.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.util._integers import check_integer

from . import (
    deposition,
    extrema,
    formation,
    freefall,
    gas_maps,
    halo,
    jeans as jeans_fields,
    kinematics,
    lensing as lens_fields,
    photometry as light,
    spectroscopy as spectrum_fields,
    stellar,
)
from ._measurements import _bars, _dynamics
from .arrays import BinsArray
from .extensions import BinQuery, _request, derived
from .registries import DEFAULT_REGISTRY

if TYPE_CHECKING:
    from .result import BinNDResult


@dataclass(frozen=True)
class FourierQueries:
    """Columns of a single discrete harmonic. Only speeds require velocities."""

    amplitude: BinQuery[BinsArray]
    phase: BinQuery[BinsArray]
    angle: BinQuery[BinsArray]
    pattern_speed: BinQuery[BinsArray]
    coefficient: BinQuery[BinsArray]
    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    inertia_pattern_speed: BinQuery[BinsArray]


@dataclass(frozen=True)
class RotationQueries:
    """Circular speed and frequencies in the specified gravitational model."""

    v_circ: BinQuery[BinsArray]
    omega: BinQuery[BinsArray]
    kappa: BinQuery[BinsArray]
    kappa_squared: BinQuery[BinsArray]
    enclosed_mass: BinQuery[BinsArray]


_MODES = range(1, 7)
_COLUMNS = {"A": "amplitude", "phase": "phase", "angle": "angle", "pattern_speed": "pattern_speed"}
_AUXILIARY = ("coefficient", "count", "mass", "inertia_pattern_speed")
_ROTATION = ("v_circ", "omega", "kappa", "kappa_squared", "enclosed_mass")


def _query(name: str, **params: Any) -> BinQuery[BinsArray]:
    spec = DEFAULT_REGISTRY.definition(name)
    if spec is None or spec.signature is None:
        raise ValueError(f"Missing radial query definition for {name!r}.")
    return _request(spec, params)


def fourier(*, m: int = 2, min_particles: int = 1) -> FourierQueries:
    """Select one mass harmonic by its physical mode number on an rxy grid.

    Modes use exact particle angles and exp(-i m phi). The physical
    orientation is -phase/m. Positive masses off the axis count toward
    min_particles. Undefined angles and speeds are NaN.

    Use ``grid[grid.queries.fourier(m=4).amplitude]`` for the m=4 amplitude.
    The inertia tensor speed always measures the quadrupole (m=2).
    """
    check_integer(m, "m", minimum=0)
    check_integer(min_particles, "min_particles")
    return FourierQueries(
        **{
            column: _query(
                f"{prefix}{m}" if m in _MODES else f"fourier_{column}", m=int(m), min_particles=int(min_particles)
            )
            for prefix, column in _COLUMNS.items()
        },
        **{column: _query(f"fourier_{column}", m=int(m), min_particles=int(min_particles)) for column in _AUXILIARY},
    )


def rotation_curve(*, method: str = "spherical", softening: float | str | SimArray = 0.0) -> RotationQueries:
    """Select r or rxy centre samples of spherical or signed midplane gravity.

    The spherical model includes the unbinned interior mass. The midplane
    model samples four azimuths using direct gravity with an optional
    constant Plummer softening length, expressed in kpc for bare numbers.
    The enclosed mass always refers to the strict spherical interior.

    Use ``curve = grid.queries.rotation_curve(method="midplane", softening="100 pc")``
    and ``grid[curve.v_circ]`` for the softened midplane circular speed.
    """
    length = _dynamics.softening_kpc(method, softening)
    return RotationQueries(**{key: _query(_rotation_name(key), method=method, softening=length) for key in _ROTATION})


def _register_harmonic(prefix: str, column: str, default_mode: int) -> None:
    name = f"{prefix}{default_mode}" if default_mode else f"fourier_{column}"
    speed = column in ("pattern_speed", "inertia_pattern_speed")
    particles = ("pos", "mass", "vel") if speed else ("pos", "mass")

    @derived(name=name, version=1, ndim=1, axis="rxy", particles=particles, raw=True, hidden=not default_mode)
    def harmonic(bins: BinNDResult, *, m: int = default_mode, min_particles: int = 1) -> np.ndarray:
        check_integer(m, "m", minimum=0)
        check_integer(min_particles, "min_particles")
        if default_mode and m != default_mode:
            raise ValueError(f"Mode {m} cannot be measured under the key {name}.")
        values = bins.queries.group(
            ("fourier", m, min_particles, speed),
            lambda: _bars.fourier_modes(bins.sim, bins, (m,), min_particles, speed),
        )
        field = values[column]
        return field if field.ndim == 1 else field[:, 0]


def _rotation_name(key: str) -> str:
    # The existing enclosed_mass bin key is cumulative over bins.
    return "rotation_enclosed_mass" if key == "enclosed_mass" else key


def _register_rotation(key: str) -> None:
    @derived(
        name=_rotation_name(key),
        version=1,
        ndim=1,
        axis=("r", "rxy"),
        particles=("pos", "mass"),
        raw=True,
        hidden=key == "enclosed_mass",
    )
    def circular(bins: BinNDResult, *, method: str = "spherical", softening: float = 0.0) -> np.ndarray:
        curve = bins.queries.group(
            ("rotation_curve", method, softening), lambda: _dynamics.rotation_curve(bins.sim, bins, method, softening)
        )
        return curve[key]


def _register_anisotropy(key: str) -> None:
    @derived(name=key, version=1, ndim=1, axis="r", particles=("pos", "mass", "vel"), raw=True)
    def anisotropy(bins: BinNDResult) -> np.ndarray:
        values = bins.queries.group("velocity_anisotropy", lambda: _dynamics.velocity_anisotropy(bins.sim, bins))
        return values[key]


def _tracer(bins: BinNDResult, family: str) -> dict[str, Any]:
    return bins.queries.group(
        ("tracer", family), lambda: _dynamics.tracer_moments(bins.sim, bins, family, "cs", diagnostics=False)
    )


def _toomre_star(bins: BinNDResult) -> SimArray:
    """Stellar Q with mass-weighted radial dispersion and the 3.36 convention."""
    return _dynamics.stability(_tracer(bins, "star"), "star", bins["kappa"])


def _toomre_gas(bins: BinNDResult) -> SimArray:
    """Gas Q with mass-weighted RMS sound speed and the pi convention."""
    return _dynamics.stability(_tracer(bins, "gas"), "gas", bins["kappa"])


def _toomre_rw(bins: BinNDResult) -> BinsArray:
    """Romeo & Wiegert (2011), equations 1 and 6–7, with thermal gas support."""
    # Both terms in the two-fluid approximation use pi, unlike the stellar Q key.
    star = np.asarray(bins["toomre_q_star"]) * (3.36 / np.pi)
    gas = np.asarray(bins["toomre_q_gas"])
    stars = _tracer(bins, "star")
    sigma = np.asarray(stars["sigma_r"])
    sound = np.asarray(_tracer(bins, "gas")["sound_speed"])
    # Form the coupling with a bounded ratio. The zero-support limit gives
    # Q=0, while an absent component or undefined kappa must propagate NaN.
    scale = np.maximum(sigma, sound)
    ratio = np.divide(np.minimum(sigma, sound), scale, out=np.zeros_like(scale), where=scale > 0)
    weight = 2 * ratio / (1 + ratio**2)
    lo, hi = np.minimum(star, gas), np.maximum(star, gas)
    quotient = np.divide(lo, hi, out=np.zeros_like(lo), where=hi > 0)
    combined = lo / (1 + weight * quotient)
    combined[stars["positive_count"] < 2] = np.nan
    return BinsArray(
        bins,
        SimArray(combined, "1"),
        name="toomre_q_rw",
        provenance={"model": "Romeo-Wiegert 2011 thin disc", "gas_support": "mass-weighted RMS cs"},
    )


@cache
def register() -> None:
    """Register the built-in scientific fields after the core types are available."""
    deposition.register()
    extrema.register()
    freefall.register()
    halo.register()
    light.register()
    formation.register()
    jeans_fields.register()
    lens_fields.register()
    spectrum_fields.register()
    stellar.register()
    kinematics.register()
    gas_maps.register()
    for mode in (0, *_MODES):
        for prefix, column in _COLUMNS.items():
            _register_harmonic(prefix, column, mode)
    for column in _AUXILIARY:
        _register_harmonic("", column, 0)
    for key in _ROTATION:
        _register_rotation(key)
    for key in ("sigma_r", "sigma_theta", "sigma_phi", "beta"):
        _register_anisotropy(key)
    for name, func, fields, requirements in (
        ("toomre_q_star", _toomre_star, ("pos", "mass", "vel"), ("kappa",)),
        ("toomre_q_gas", _toomre_gas, ("mass", "cs"), ("kappa",)),
        ("toomre_q_rw", _toomre_rw, (), ("toomre_q_star", "toomre_q_gas")),
    ):
        derived(name=name, version=1, ndim=1, axis="rxy", particles=fields, requires=requirements, raw=True)(func)


class ScienceQueries:
    """One typed set of scientific query factories for recipes and measured grids."""

    fourier = staticmethod(fourier)
    rotation_curve = staticmethod(rotation_curve)
    column_density = staticmethod(gas_maps.column_density)
    gas_projection = staticmethod(gas_maps.gas_projection)
    kinematics = staticmethod(kinematics.kinematics)
    spin = staticmethod(stellar.spin)
    abundance = staticmethod(stellar.abundance)
    star_formation = staticmethod(formation.star_formation)
    jeans = staticmethod(jeans_fields.jeans)
    lensing = staticmethod(lens_fields.lensing)
    spectroscopy = staticmethod(spectrum_fields.spectroscopy)
    deposit = staticmethod(deposition.deposit)
    extrema = staticmethod(extrema.extrema)
    free_fall = staticmethod(freefall.free_fall)
    cgm = staticmethod(halo.cgm)
    equilibrium = staticmethod(halo.equilibrium)
    photometry = staticmethod(light.photometry)
