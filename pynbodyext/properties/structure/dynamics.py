"""Calculator adapters for the radial dynamical measurements."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PropertyBase
from pynbodyext.calculate.bins._measurements._dynamics import (
    _SPEED,
    _array,
    _curve,
    _frequencies,
    _geometry as _geometry,
    _total as _total,
    epicyclic_frequency,
    rotation_curve,
    stability,
    tracer_moments,
    velocity_anisotropy,
)
from pynbodyext.properties._axes import _resolve_sequence, freeze_axis

__all__ = ["RotationCurve", "ToomreQ", "VelocityAnisotropy", "epicyclic_frequency"]


def _same_frame(bins: Any) -> None:
    if isinstance(bins, CalculatorBase) and bins.scope.transforms:
        raise ValueError("Apply transforms to the measurement or its Pipeline, not the input axis or curve.")


@PropertyBase.dataclass
class RotationCurve(PropertyBase[dict[str, Any]]):
    """Measure circular speed and epicyclic frequency at radial bin centres.

    Parameters
    ----------
    bins : Bin1D
        Untransformed radial grid on the same selection and frame.
    method : {"spherical", "midplane"}, keyword-only, default spherical
        Enclosed mass or four in-plane gravity samples.
    softening : length or calculator, keyword-only, default 0.0
        Plummer length for midplane gravity. Bare values are in kpc.

    Returns
    -------
    dict
        ``.run(sim).value`` contains radius in kpc, v_circ in km/s and omega and
        kappa in km/s/kpc per bin. The spherical model adds enclosed_mass in Msol.

    See Also
    --------
    ToomreQ : Use this curve in a disc stability estimate.

    Notes
    -----
    Use r or rxy in the desired frame. The spherical model includes all
    selected mass strictly inside each center in 3D, even below the first
    bin. The midplane model samples the signed inward radial force at four
    azimuths in the xy plane using direct gravity and optional Plummer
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

    bins: Param[BinNDResult]
    method: str = Param.static(default="spherical", kw_only=True)
    softening: Param[Any] = Param(default=0.0, target_units="kpc", kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        if self.method not in ("spherical", "midplane"):
            raise ValueError("method must be spherical or midplane.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Evaluate circular speed and epicyclic frequency at the supplied radial bin centres."""
        return rotation_curve(sim, params.bins, params.method, params.softening)


def _use_curve(curve: Any, result: dict[str, Any]) -> None:
    if isinstance(curve, Mapping):
        for key in ("r_min", "r_max"):
            other = _array(curve[key], "kpc")
            if other.shape != result[key].shape or not np.allclose(other, np.asarray(result[key]), rtol=1e-12, atol=0):
                raise ValueError("Rotation curve and tracer bins must match physically.")
        curve = curve["v_circ"]
    speed = _array(curve, _SPEED)
    gaps = np.asarray(result["r_min"])[1:] != np.asarray(result["r_max"])[:-1]
    result.update(_frequencies(np.asarray(result["radius"]), speed, gaps))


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

    bins: Param[BinNDResult]
    family: str = Param.static(default="star", kw_only=True)
    rotation_curve: Param[Any] = Param(default=None, kw_only=True)
    sound_speed_field: str = Param.static(default="cs", kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        _same_frame(self.rotation_curve)
        freeze_axis(self, "rotation_curve")
        if self.family not in ("star", "gas"):
            raise ValueError("family must be star or gas.")
        if not isinstance(self.sound_speed_field, str) or not self.sound_speed_field.strip():
            raise ValueError("sound_speed_field must be a field name.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve individual rotation curve speeds in km/s for the stability calculation."""
        values = super().resolve_params(runtime)
        _resolve_sequence(runtime, values, "rotation_curve", _SPEED)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Combine tracer surface density and velocity support with epicyclic frequency to estimate Toomre Q."""
        bins = params.bins
        result = _geometry(sim, bins, "rxy")
        if params.rotation_curve is None:
            _curve(sim, bins, result, "spherical", 0.0)
        else:
            _use_curve(params.rotation_curve, result)

        result.update(tracer_moments(sim, bins, params.family, params.sound_speed_field))
        result["Q"] = stability(result, params.family, result["kappa"])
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
        return velocity_anisotropy(sim, params.bins)
