"""Scientific measurements registered on the standard bin query service.

Particle membership and the numerical group cache belong to one live grid.
Only the public columns actually requested need to enter its archive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.bins._column_docs import Column, ColumnGroup, column_metadata
from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.calculate.bins.extensions import BinQuery, _named_request as _query, derived
from pynbodyext.calculate.bins.measurements import dynamics, particle_kernel
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util._integers import check_integer

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.measurements import ParticleInputs


@dataclass(frozen=True)
class FourierQueries:
    """Columns of a single discrete harmonic. Only speeds require velocities."""

    amplitude: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the mass-normalized amplitude of the {mode} Fourier harmonic in each projected ring.",
            "The dimensionless amplitude is |C_m|. Perfect alignment modulo 2π/m gives unity for m > 0.",
        )
    )
    phase: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Return the complex phase of the {mode} mass harmonic in radians for each projected ring.",
            "The phase is arg(C_m) in radians. Mode zero and |C_m| ≤ 10⁻¹² give NaN.",
        )
    )
    angle: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the physical orientation of the {mode} harmonic as minus its phase divided by the mode number.",
            "Orientation is −arg(C_m)/m in radians modulo 2π/m. Mode zero and |C_m| ≤ 10⁻¹² give NaN.",
        )
    )
    pattern_speed: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Estimate the instantaneous {mode} pattern speed in each projected ring using particle velocities.",
            "With fixed ring membership, Ω_p = Re(Σ w_j φ̇_j/Σ w_j) in km/s/kpc, with φ̇ = (x v_y − y "
            "v_x)/R². No radial flux term is included. Mode zero and |C_m| ≤ 10⁻¹² give NaN.",
        )
    )
    coefficient: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Average the complex wave exp(-i m phi) with particle mass weights in each projected ring.",
            "The coefficient is complex and dimensionless. With the negative exponential convention its "
            "phase is −m times the physical orientation.",
        )
    )
    count: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Count positive-mass particles off the rotation axis contributing to each ring's harmonics.",
            "Count each assigned particle with positive mass and R > 0 once, even below min_particles.",
        )
    )
    mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the off-axis particle mass used to normalize each ring's Fourier coefficients.",
            "Sum the masses in Msol of the contributing particles, even below min_particles.",
        )
    )
    inertia_pattern_speed: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Estimate the quadrupole pattern speed from the time derivative of the planar inertia tensor.",
            "For z = x + i y and ż = v_x + i v_y, Ω = Im(Σ M z ż / Σ M z²) in km/s/kpc. This is always a "
            "quadrupole with radial weighting. An undersampled ring or |Σ M z²| ≤ 10⁻¹² Σ M |z|² gives "
            "NaN.",
        )
    )


@dataclass(frozen=True)
class RotationQueries:
    """Circular speed and frequencies in the specified gravitational model."""

    v_circ: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Compute circular speed at bin centres from spherical enclosed mass or signed midplane gravity.",
            "For spherical gravity v_c = sqrt(G M(<R)/R) in km/s. The midplane option uses four signed "
            "inward accelerations, giving NaN for a negative mean inward force.",
        )
    )
    omega: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide circular speed by radius to obtain the orbital angular frequency at each bin centre.",
            "The circular orbit frequency Ω = v_c/R is in km/s/kpc. It does not measure the angular speed "
            "of a density pattern.",
        )
    )
    kappa: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Estimate the epicyclic frequency from the rotation curve where its squared value is nonnegative.",
            "Take sqrt(2 (v_c/R)² d ln(R v_c)/d ln R) in km/s/kpc with unequal log spacing. Missing or "
            "zero speeds split the fit. Isolated samples and negative κ² give NaN.",
        )
    )
    kappa_squared: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Estimate squared epicyclic frequency from the rotation curve, retaining negative values.",
            "κ² = 2 Ω² d ln(R v_c)/d ln R in (km/s/kpc)². Estimate the slope between adjacent positive "
            "speeds, respecting gaps and retaining negative κ².",
        )
    )
    enclosed_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum all selected mass strictly inside the sphere at each rotation-curve sampling radius.",
            "M(<R) is in Msol and stays spherical even with method='midplane'.",
        )
    )


_MODES = range(1, 7)
_COLUMNS = {"A": "amplitude", "phase": "phase", "angle": "angle", "pattern_speed": "pattern_speed"}
_AUXILIARY = tuple(name for name in FourierQueries.__annotations__ if name not in _COLUMNS.values())
_ROTATION = tuple(RotationQueries.__annotations__)


@query_factory
def fourier(*, m: int = 2, min_particles: int = 1) -> FourierQueries:
    """Select one mass harmonic by its physical mode number on an rxy grid.

    Parameters
    ----------
    m : int, optional
        Nonnegative harmonic number, defaulting to 2. The orientation is undefined for m=0.
    min_particles : int, optional
        Minimum number of contributing particles, defaulting to one. Undersampled rings give NaN
        for the amplitude.

    Returns
    -------
    FourierQueries
        Complex coefficient, amplitude, phase, angle, speed estimators and supporting mass and
        count requests.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    In a centred face-on rxy ring use C_m = sum(M exp(-i m phi))/sum(M). The amplitude is
    |C_m| and for positive m the orientation is -arg(C_m)/m in radians. Only positive masses
    off the axis count toward min_particles. Speeds require rest-frame velocities. The
    inertia-tensor speed always uses the quadrupole. Use
    ``grid[grid.queries.fourier(m=4).amplitude]`` on a measured grid for the m=4 amplitude.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("rxy", edges=[0, 1, 2])
    >>> key = grid.queries.fourier(m=4, min_particles=20).amplitude
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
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


@query_factory
def rotation_curve(
    *,
    method: str = "spherical",
    softening: float | str | SimArray = 0.0,
    solver: str = "direct",
    theta: float = 0.5,
    multipole_order: int = 3,
    threads: int = 0,
    nphi: int = 4,
) -> RotationQueries:
    """Select r or rxy centre samples of spherical or signed midplane gravity.

    Parameters
    ----------
    method : {"spherical", "midplane"}, optional
        Choose spherical enclosed mass by default or signed midplane gravity.
    softening : float, str or SimArray, optional
        Plummer softening length for midplane gravity, in kpc for bare values. Defaults to zero.
    solver : {"direct", "tree", "fmm"}, default "direct"
        Isolated particle solver for the midplane model.
    theta : float, default 0.5
        Tree or FMM opening angle. Zero resolves individual particles.
    multipole_order : int, default 3
        Derivative order for tree (0–5) or FMM (2–5).
    threads : int, default 0
        Particle gravity workers. Zero inherits the native setting.
    nphi : int, default 4
        Equally spaced midplane azimuths starting at +x. Use at least four.

    Returns
    -------
    RotationQueries
        Circular speed, angular and epicyclic frequencies, squared epicyclic frequency and
        spherical enclosed mass.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    At r or rxy bin centres the spherical model uses v_c² = G M(<R)/R from all selected
    mass, including the unbinned interior. Midplane gravity instead uses signed radial
    acceleration averaged over ``nphi`` azimuths with optional Plummer softening. The enclosed_mass column
    remains spherical for either model. For example, use
    ``grid.queries.rotation_curve(method="midplane", softening="100 pc").v_circ`` to select
    a softened midplane speed.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("rxy", edges=[0, 1, 2])
    >>> key = grid.queries.rotation_curve(method="spherical").v_circ
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    length = dynamics.softening_kpc(method, softening)
    solver, theta, multipole_order, threads, nphi = dynamics.rotation_settings(
        method, solver, theta, multipole_order, threads, nphi
    )
    options = {
        "method": method,
        "softening": length,
        "solver": solver,
        "theta": theta,
        "multipole_order": multipole_order,
        "threads": threads,
        "nphi": nphi,
    }
    return RotationQueries(**{key: _query(_rotation_name(key), **options) for key in _ROTATION})


def _register_harmonic(prefix: str, column: str, default_mode: int) -> None:
    name = f"{prefix}{default_mode}" if default_mode else f"fourier_{column}"
    speed = column in ("pattern_speed", "inertia_pattern_speed")
    particles = ("pos", "mass", "vel") if speed else ("pos", "mass")

    # Demonstrate general harmonics with a mode without a numbered shortcut.
    sample_mode = default_mode or (max(_MODES) + 1 if column in _COLUMNS.values() else 2)
    notes = "Use face-on rxy rings. Only positive masses M_j at R > 0 contribute."
    if column not in ("count", "mass", "inertia_pattern_speed"):
        mode = f"m = {sample_mode}" if default_mode or column == "coefficient" else "the requested mode m"
        notes += f" For {mode}, w_j = M_j exp(−i m φ_j) and C_m = Σ w_j / Σ M_j. Undersampled rings give NaN."
    example = ColumnGroup(
        axis="rxy",
        sample="sim.star",
        inputs="stellar masses" + (" and rest-frame velocities" if speed else ""),
        notes=notes,
        factory=fourier,
        arguments=f"(m={sample_mode})",
        result=FourierQueries,
    )

    @derived(name=name, version=1, ndim=1, axis="rxy", particles=particles, raw=True, hidden=not default_mode)
    @example.document(column, mode=f"m={default_mode}" if default_mode else "selected")
    @particle_kernel
    def harmonic(bins: ParticleInputs, *, m: int = default_mode, min_particles: int = 1) -> np.ndarray:
        check_integer(m, "m", minimum=0)
        check_integer(min_particles, "min_particles")
        if default_mode and m != default_mode:
            raise ValueError(f"Mode {m} cannot be measured under the key {name}.")
        values = dynamics.fourier(bins.sim, bins, (m,), min_particles, speed)
        field = values[column]
        return field if field.ndim == 1 else field[:, 0]


def _rotation_name(key: str) -> str:
    # The existing enclosed_mass bin key is cumulative over bins.
    return "rotation_enclosed_mass" if key == "enclosed_mass" else key


_ROTATION_EXAMPLE = ColumnGroup(
    axis="rxy",
    factory=rotation_curve,
    result=RotationQueries,
    inputs="masses for all gravitating families",
    notes="Use positive centres R on r or rxy. The default spherical model includes all selected mass "
    "strictly inside the 3D radius R, including any interior below the first bin.",
)


def _register_rotation(key: str) -> None:
    @derived(
        name=_rotation_name(key),
        version=2,
        ndim=1,
        axis=("r", "rxy"),
        particles=("pos", "mass"),
        raw=True,
        hidden=key == "enclosed_mass",
    )
    @_ROTATION_EXAMPLE.document(key)
    @particle_kernel
    def circular(
        bins: ParticleInputs,
        *,
        method: str = "spherical",
        softening: float = 0.0,
        solver: str = "direct",
        theta: float = 0.5,
        multipole_order: int = 3,
        threads: int = 0,
        nphi: int = 4,
    ) -> np.ndarray:
        curve = dynamics.circular(bins.sim, bins, method, softening, solver, theta, multipole_order, threads, nphi)
        return curve[key]


_ANISOTROPY = ColumnGroup(
    axis="r",
    inputs="masses and rest-frame velocities",
    notes="Exclude the origin. In each spherical shell, subtract the mass-weighted mean of each "
    "component and take population moments using positive masses.",
)


def _register_anisotropy(key: str, docs: Column) -> None:
    @derived(name=key, version=1, ndim=1, axis="r", particles=("pos", "mass", "vel"), raw=True)
    @_ANISOTROPY.document(key, docs)
    @particle_kernel
    def anisotropy(bins: ParticleInputs) -> np.ndarray:
        values = dynamics.anisotropy(bins.sim, bins)
        return values[key]


def _tracer(bins: ParticleInputs, family: str) -> dict[str, Any]:
    return dynamics.tracer(bins.sim, bins, family, "cs", diagnostics=False)


@particle_kernel
def _toomre_star(bins: Any) -> SimArray:
    """Estimate stellar Toomre Q from radial dispersion, surface density and epicyclic frequency.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    Q_* = κ σ_R/(3.36 G Σ_*) uses mass-weighted cylindrical radial dispersion and stellar
    surface density. Use face-on thin-disc rings with κ from the full selected spherical
    mass model. Restricting the grid to one family also restricts gravity.

    Examples
    --------
    Use a centred, face-on snapshot sim with physical kpc positions and all mass components, stellar rest-frame velocities and gas sound speed cs.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("rxy", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "toomre_q_star"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    return dynamics.stability(_tracer(bins, "star"), "star", bins.columns["kappa"])


@particle_kernel
def _toomre_gas(bins: Any) -> SimArray:
    """Estimate gas Toomre Q using the mass-weighted RMS sound speed for thermal support.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    Q_g = κ c/(π G Σ_g) uses c = sqrt(Σ m cs²/Σ m) and gas surface density. Use face-on
    thin-disc rings with κ from the full selected spherical mass model. Restricting the grid
    to one family also restricts gravity.

    Examples
    --------
    Use a centred, face-on snapshot sim with physical kpc positions and all mass components, stellar rest-frame velocities and gas sound speed cs.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("rxy", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "toomre_q_gas"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    return dynamics.stability(_tracer(bins, "gas"), "gas", bins.columns["kappa"])


@particle_kernel
def _toomre_rw(bins: Any) -> BinsArray:
    """Combine stellar and gas stability using the Romeo-Wiegert thin-disc approximation.

    Returns
    -------
    BinsArray
        One value per cell in grid axis order.

    Notes
    -----
    The Romeo–Wiegert estimate uses 1/Q = 1/min(S,T) + W/max(S,T), where S = κ σ_R/(π G
    Σ_*), T = κ c/(π G Σ_g) and W = 2 σ_R c/(σ_R²+c²). Use stellar dispersion σ_R and gas
    RMS sound speed c. Require both components and at least two positive-mass off-axis
    stars. Zero support gives Q = 0. Use face-on thin-disc rings with κ from the full
    selected spherical mass model. Restricting the grid to one family also restricts
    gravity.

    See Romeo & Wiegert (2011), equations 1 and 6–7, with thermal gas support.

    Examples
    --------
    Use a centred, face-on snapshot sim with physical kpc positions and all mass components, stellar rest-frame velocities and gas sound speed cs.

    >>> from pynbodyext.calculate import Bin1D
    >>> plan = Bin1D("rxy", edges=[0, 1, 2, 3], include_rightmost=False)
    >>> grid = plan(sim)
    >>> key = "toomre_q_rw"
    >>> value = grid[key]
    >>> assert value.shape == grid.shape_bins
    """
    # Both terms in the two-fluid approximation use pi, unlike the stellar Q key.
    star = np.asarray(bins.columns["toomre_q_star"]) * (3.36 / np.pi)
    gas = np.asarray(bins.columns["toomre_q_gas"])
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
    """Declare projections for radial dynamics and stellar harmonics."""
    for mode in (0, *_MODES):
        for prefix, column in _COLUMNS.items():
            _register_harmonic(prefix, column, mode)
    for column in _AUXILIARY:
        _register_harmonic("", column, 0)
    for key in _ROTATION:
        _register_rotation(key)
    _register_anisotropy(
        "sigma_r",
        Column(
            "Measure the mass-weighted dispersion of radial velocities in spherical shells.",
            "σ_r is the square root of the weighted variance of v·r̂ in km/s.",
        ),
    )
    _register_anisotropy(
        "sigma_theta",
        Column(
            "Measure the mass-weighted dispersion of polar velocities in spherical shells.",
            "σ_theta is the RMS residual along the polar unit vector e_phi × r̂ in km/s.",
        ),
    )
    _register_anisotropy(
        "sigma_phi",
        Column(
            "Measure the mass-weighted dispersion of azimuthal velocities in spherical shells.",
            "σ_phi is the RMS azimuthal residual in km/s, taking the +y direction on the polar axis.",
        ),
    )
    _register_anisotropy(
        "beta",
        Column(
            "Compare tangential and radial velocity variances to measure orbital anisotropy in spherical shells.",
            "β = 1 − (σ_theta² + σ_phi²)/(2 σ_r²). Positive β favours radial motion. Zero radial variance gives NaN.",
        ),
    )

    for name, func, fields, requirements in (
        ("toomre_q_star", _toomre_star, ("pos", "mass", "vel"), ("kappa",)),
        ("toomre_q_gas", _toomre_gas, ("mass", "cs"), ("kappa",)),
        ("toomre_q_rw", _toomre_rw, (), ("toomre_q_star", "toomre_q_gas")),
    ):
        derived(name=name, version=1, ndim=1, axis="rxy", particles=fields, requires=requirements, raw=True)(func)
