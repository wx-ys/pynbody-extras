"""Calculator adapters for the radial dynamical measurements."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PropertyBase
from pynbodyext.calculate.bins._dynamics import (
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

from ._gas import freeze_axis
from .ppv import _resolve_sequence

__all__ = ["RotationCurve", "ToomreQ", "VelocityAnisotropy", "epicyclic_frequency"]


def _same_frame(bins: Any) -> None:
    if isinstance(bins, CalculatorBase) and bins.scope.transforms:
        raise ValueError("Apply transforms to the measurement or its Pipeline, not the input axis or curve.")


@PropertyBase.dataclass
class RotationCurve(PropertyBase[dict[str, Any]]):
    """Measure circular speed and epicyclic frequency at Bin1D centers.

    Use r or rxy in the desired frame. The spherical model includes all
    selected mass strictly inside each center in 3D, even below the first
    bin. The midplane model samples the signed inward radial force at four
    azimuths in the xy plane using direct gravity and optional Plummer
    softening (bare kpc). Outward forces have no circular speed. In both
    models kappa uses epicyclic_frequency and breaks at gaps in coverage.
    The source is the selected snapshot, without implicit parent particles.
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
    """Thin one-component Toomre stability in annuli of a Bin1D("rxy").

    The default spherical gravity uses the whole supplied selection. Pass
    a RotationCurve calculator on matching bins to choose a separate mass
    distribution, or circular speeds at the ring centers in km/s.
    Select family="star" for sigma_R kappa/(3.36 G Sigma) or family="gas"
    for c_s kappa/(pi G Sigma). The latter uses a supplied sound speed
    field and its mass-weighted RMS. Use a centered, face-on frame.

    Surface density uses all tracer mass. On-axis particles have no radial
    direction and do not contribute to the stellar dispersion or v_phi.
    Empty or zero-mass bins and undefined frequencies have NaN Q.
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
        values = super().resolve_params(runtime)
        _resolve_sequence(runtime, values, "rotation_curve", _SPEED)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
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
    """Mass-weighted beta = 1 - (sigma_theta² + sigma_phi²)/(2 sigma_r²).

    Use Bin1D("r"). Subtract the shell mean of each spherical velocity
    component, including streaming rotation. The local polar basis uses
    azimuth zero on the z-axis. Exclude particles at the origin. Undefined
    moments and bins without radial dispersion have NaN beta.
    """

    signature_name = "pynbodyext.properties.VelocityAnisotropy"

    bins: Param[BinNDResult]

    def __post_init__(self) -> None:
        _same_frame(self.bins)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        return velocity_anisotropy(sim, params.bins)
