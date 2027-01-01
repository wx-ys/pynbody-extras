"""Calculator adapters for the radial dynamical measurements."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.measurements import dynamics, owned, particle_inputs
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.nodes.sequences import freeze_axis, resolve_sequence
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.kernels.dynamics import _SPEED, _array, circular_frequencies
from pynbodyext.util._integers import check_integer

__all__ = ["RotationCurve", "ToomreQ", "VelocityAnisotropy", "FourierModes"]


@PropertyBase.dataclass
class RotationCurve(PropertyBase[dict[str, Any]]):
    """Measure circular speed and epicyclic frequency at radial bin centres.

    Parameters
    ----------
    bins : Bin1D
        Untransformed radial grid on the same selection and frame.
    method : {"spherical", "midplane"}, keyword-only, default spherical
        Enclosed mass or the azimuthal mean of sampled in-plane radial forces.
    softening : length or calculator, keyword-only, default 0.0
        Plummer length for midplane gravity. Bare values are in kpc.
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
    dict
        ``.run(sim).value`` contains radius in kpc, v_circ in km/s and omega and
        kappa in km/s/kpc per bin. Both methods return spherical enclosed_mass in Msol.

    See Also
    --------
    ToomreQ : Use this curve in a disc stability estimate.

    Notes
    -----
    Use r or rxy in the desired frame. The spherical model includes all
    selected mass strictly inside each center in 3D, even below the first
    bin. The midplane model averages the signed inward radial force at
    ``nphi`` azimuths in the xy plane using the chosen solver and optional Plummer
    softening (bare kpc). Outward forces have no circular speed. In both
    models kappa uses epicyclic_frequency and breaks at gaps in coverage.
    The source is the selected snapshot, without implicit parent particles.

    Examples
    --------
    Let stars have two 1e7 Msol particles each at 1 and 3 kpc from the origin.

    >>> from pynbodyext.properties import RotationCurve
    >>> from pynbodyext.calculate import Bin1D
    >>> axis = Bin1D("r", edges=[0, 4])
    >>> curve = RotationCurve(axis)(stars)
    >>> assert curve["enclosed_mass"][0] == 2e7
    """

    signature_name = "pynbodyext.properties.RotationCurve"
    signature_version = 1

    bins: Param[BinNDResult]
    method: str = Param.static(default="spherical", kw_only=True)
    softening: Param[Any] = Param(default=0.0, target_units="kpc", kw_only=True)
    solver: str = Param.static(default="direct", kw_only=True)
    theta: float = Param.static(default=0.5, kw_only=True)
    multipole_order: int = Param.static(default=3, kw_only=True)
    threads: int = Param.static(default=0, kw_only=True)
    nphi: int = Param.static(default=4, kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        dynamics.rotation_settings(self.method, self.solver, self.theta, self.multipole_order, self.threads, self.nphi)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Evaluate circular speed and epicyclic frequency at the supplied radial bin centres."""
        return owned(
            dynamics.circular(
                sim,
                particle_inputs(params.bins),
                params.method,
                params.softening,
                params.solver,
                params.theta,
                params.multipole_order,
                params.threads,
                params.nphi,
            )
        )


def _use_curve(curve: Any, result: dict[str, Any]) -> None:
    if isinstance(curve, Mapping):
        for key in ("r_min", "r_max"):
            other = _array(curve[key], "kpc")
            if other.shape != result[key].shape or not np.allclose(other, np.asarray(result[key]), rtol=1e-12, atol=0):
                raise ValueError("Rotation curve and tracer bins must match physically.")
        curve = curve["v_circ"]
    speed = _array(curve, _SPEED)
    gaps = np.asarray(result["r_min"])[1:] != np.asarray(result["r_max"])[:-1]
    result.update(circular_frequencies(np.asarray(result["radius"]), speed, gaps))


@PropertyBase.dataclass
class ToomreQ(PropertyBase[dict[str, Any]]):
    """Measure the thin-disc Toomre Q of a single component in cylindrical rings.

    Parameters
    ----------
    bins : Bin1D
        Untransformed radial grid on the same selection and frame.
    family : {"star", "gas"}, keyword-only, default star
        Tracer family in the current selection.
    rotation_curve : array-like or calculator, keyword-only, optional
        Circular speeds at the same radii, bare km/s, or a RotationCurve result
        supplied through a calculator.
    sound_speed_field : str, keyword-only, default cs
        Gas sound speed field convertible to km/s.

    Returns
    -------
    dict
        ``.run(sim).value`` contains dimensionless Q, surface_density in Msol/kpc²
        and radial dispersion in km/s for stellar tracers.

    See Also
    --------
    RotationCurve : Supply a separately measured circular speed profile.

    Notes
    -----
    The default spherical gravity uses the whole supplied selection. Pass
    a RotationCurve calculator on matching bins to choose a separate mass
    distribution, or circular speeds at the ring centers in km/s.
    Select family="star" for sigma_R kappa/(3.36 G Sigma) or family="gas"
    for c_s kappa/(pi G Sigma). The latter uses a supplied sound speed
    field and its mass-weighted RMS. Use a centered, face-on frame.

    Surface density uses all tracer mass. On-axis particles have no radial
    direction and do not contribute to the stellar dispersion or v_phi.
    Empty or zero-mass bins and undefined frequencies have NaN Q.

    Examples
    --------
    Take a cold stellar disc in kpc, with circular orbits at 1 and 3 kpc.

    >>> from pynbodyext.properties import ToomreQ
    >>> from pynbodyext.calculate import Bin1D
    >>> import numpy as np
    >>> rings = Bin1D("rxy", edges=[0, 2, 4])
    >>> out = ToomreQ(rings, rotation_curve=[100, 100])(stars)
    >>> assert np.allclose(out["Q"], 0)
    """

    signature_name = "pynbodyext.properties.ToomreQ"
    signature_version = 1

    bins: Param[BinNDResult]
    family: str = Param.static(default="star", kw_only=True)
    rotation_curve: Param[Any] = Param(default=None, kw_only=True)
    sound_speed_field: str = Param.static(default="cs", kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        _same_frame(self.rotation_curve, argument="the rotation curve")
        freeze_axis(self, "rotation_curve")
        if self.family not in ("star", "gas"):
            raise ValueError("family must be star or gas.")
        if not isinstance(self.sound_speed_field, str) or not self.sound_speed_field.strip():
            raise ValueError("sound_speed_field must be a field name.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve individual rotation curve speeds in km/s for the stability calculation."""
        values = super().resolve_params(runtime)
        resolve_sequence(runtime, values, "rotation_curve", _SPEED)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Combine tracer surface density and velocity support with epicyclic frequency to estimate Toomre Q."""
        bins = particle_inputs(params.bins)
        if params.rotation_curve is None:
            if bins.ndim != 1 or bins.axes[0].prop != "rxy":
                raise ValueError("Use a Bin1D axis over rxy.")
            result = owned(dynamics.circular(sim, bins, "spherical", 0.0))
        else:
            result = dynamics.geometry(sim, bins, "rxy")
            _use_curve(params.rotation_curve, result)

        tracer = dynamics.tracer(sim, bins, params.family, params.sound_speed_field, diagnostics=True)
        result.update(owned(tracer))
        result.pop("positive_count", None)
        result["Q"] = dynamics.stability(result, params.family, result["kappa"])
        return result


@PropertyBase.dataclass
class VelocityAnisotropy(PropertyBase[dict[str, Any]]):
    """Measure the mass-weighted spherical velocity anisotropy in each shell.

    Parameters
    ----------
    bins : Bin1D
        Untransformed radial grid on the same selection and frame.

    Returns
    -------
    dict
        ``.run(sim).value`` contains beta and spherical component dispersions in km/s
        per shell.

    See Also
    --------
    ToomreQ : Measure cylindrical dispersion in a disc.

    Notes
    -----
    Compute beta = 1 - (sigma_theta² + sigma_phi²)/(2 sigma_r²).
    Subtract the mass-weighted mean of each spherical velocity component
    in each shell. Use a centred position and velocity frame. The polar
    basis uses azimuth zero on the z-axis. The origin is excluded.
    Undefined dispersions and vanishing radial dispersion yield NaN.

    Examples
    --------
    For a stellar disc in kpc on circular orbits the radial dispersion vanishes.

    >>> from pynbodyext.properties import VelocityAnisotropy
    >>> from pynbodyext.calculate import Bin1D
    >>> import numpy as np
    >>> out = VelocityAnisotropy(Bin1D("r", edges=[0, 4]))(stars)
    >>> assert np.isnan(out["beta"][0])
    """

    signature_name = "pynbodyext.properties.VelocityAnisotropy"

    bins: Param[BinNDResult]

    def __post_init__(self) -> None:
        _same_frame(self.bins)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Combine mass-weighted radial and tangential dispersions into a shell anisotropy profile."""
        return owned(dynamics.anisotropy(sim, particle_inputs(params.bins)))


@PropertyBase.dataclass
class FourierModes(PropertyBase[dict[str, Any]]):
    """Measure mass-weighted azimuthal harmonics and optional pattern speeds in annuli.

    Select the stellar disc, centre it and align it with the xy plane.
    Supply finite ``pos`` and nonnegative ``mass`` with physical units.
    For speeds, also supply ``vel`` in the disc rest frame.

    Parameters
    ----------
    bins : Bin1D or BinNDResult
        Ordered, non-overlapping ``rxy`` annuli with particle membership
        in the same frame and selection. Apply transforms to the measurement.
    modes : sequence of int, default (0, 1, 2, 3, 4, 5, 6)
        Distinct nonnegative harmonics in output order. Include 2 for a bar.
    min_particles : int, default 1
        Minimum count of positive-mass particles off the symmetry axis per ring.
    pattern_speed : bool, default True
        Compute both harmonic and inertia rates. False skips velocity access.

    Returns
    -------
    dict
        ``.run(sim).value`` contains ``r_min``, ``r_max``, ``radius`` (kpc),
        ``count`` and ``mass`` (Msol) per ring. Columns follow ``modes``.
        ``coefficient``, ``amplitude``, ``phase`` and ``angle`` have shape
        (ring, mode), with both angles in radians. Optional ``pattern_speed``
        has the same shape and ``inertia_pattern_speed`` has one value per
        ring, both in km s^-1 kpc^-1.

    See Also
    --------
    BarStructure : Find the coherent interval around the strongest m=2 ring.
    DehnenBar : Measure a smooth-window rate including radial flux.
    pynbodyext.extensions.properties.generic.PatternSpeed : Whole-sample inertia rate.

    Notes
    -----
    At each particle's exact azimuth, set ``w = M exp(-i m phi)``.
    The coefficient is ``C_m = sum(w) / sum(M)``, the amplitude is its
    modulus, the phase is ``arg(C_m)`` and the physical angle is
    ``-arg(C_m) / m`` modulo ``2 pi / m``. At fixed membership and mass,
    the angle derivative is ``Re(sum(w dphi/dt) / sum(w))``, positive
    from +x to +y. The inertia estimate includes radius-squared weighting
    and radial motion, so it can differ from the m=2 harmonic rate.

    Empty and undersampled rings give NaN coefficients. Phase, angle and
    harmonic rate are NaN for m=0 or amplitudes at or below 1e-12.
    The inertia rate has its own quadrupole threshold.

    Examples
    --------
    For a face-on stellar sample ``sim`` and a ``Bin1D("rxy", nbins=20)`` plan ``rings``,
    request only the second harmonic without reading velocities.

    >>> from pynbodyext.properties import FourierModes
    >>> data = FourierModes(rings, modes=(2,), pattern_speed=False).run(sim).value
    >>> a2 = data["amplitude"][:, 0]
    >>> "pattern_speed" in data
    False
    """

    signature_name = "pynbodyext.properties.FourierModes"
    bins: Param[BinNDResult]
    modes: Sequence[int] = Param.static(default=(0, 1, 2, 3, 4, 5, 6), kw_only=True)
    min_particles: int = Param.static(default=1, kw_only=True)
    pattern_speed: bool = Param.static(default=True, kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        for mode in self.modes:
            check_integer(mode, "mode", minimum=0)
        if not len(self.modes) or len(set(self.modes)) != len(self.modes):
            raise ValueError("Supply distinct nonnegative modes.")
        self.modes = tuple(map(int, self.modes))
        record_init_value(self, "modes", self.modes)
        check_integer(self.min_particles, "min_particles")
        if not isinstance(self.pattern_speed, bool):
            raise ValueError("pattern_speed must be a boolean.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Compute mass-weighted harmonics in each annulus and optionally their instantaneous pattern speeds."""
        return owned(
            dynamics.fourier(
                sim, particle_inputs(params.bins), params.modes, params.min_particles, params.pattern_speed
            )
        )
