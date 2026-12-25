"""Deposit a selected particle view into a velocity-resolved cube."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext._assembly import resolve_post
from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins._projection import _grid
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes._sequences import _resolve_sequence, freeze_axis
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.post import BoundPost
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.kernels.spectra import _spectral_sum
from pynbodyext.util._particle_fields import gas_scalar, gas_volume, scalar_weights
from pynbodyext.util.arrays import scalar_in_units as _scalar

from ._spectra import _SPEED, _line_widths, _velocity_edges

__all__ = ["PPVCube"]


@PropertyBase.dataclass
class PPVCube(PropertyBase[dict[str, Any]]):
    """Deposit an optically thin line onto Cartesian pixels and velocity channels.

    Select particles with positions and velocities in a common frame. The example
    uses unit solar masses.

    Parameters
    ----------
    bins : BinND
        Two Cartesian axes perpendicular to the line of sight.
    velocity_edges : sequence
        Increasing channel boundaries, bare in km/s.
    weight_field : str, default "mass"
        Extensive particle weight to deposit.
    emissivity_field : str, optional
        Volume emissivity in erg/s/cm³ for luminosity weights.
    systemic_velocity : velocity, default 0
        Recession velocity to subtract, bare in km/s.
    instrumental_sigma : velocity, default 0
        Gaussian instrumental standard deviation in km/s.
    atomic_mass : mass, optional
        Particle mass for thermal broadening, bare in g.
    temperature_field : str, default "temp"
        Particle temperatures in K.

    Returns
    -------
    dict
        .run(sim).value contains cube with one weight per (x, y, velocity) bin,
        spatial and velocity edges and line-of-sight geometry.

    See Also
    --------
    ppv_spectrum : Sum over selected pixels without rebinning velocities.

    Notes
    -----
    Use two Cartesian Bin1D axes in bins. The remaining positive coordinate
    gives the receding velocity, after subtracting systemic_velocity. All
    numeric velocities use km/s. Set weight_field to an extensive quantity
    per particle (default mass), or supply volume emissivity in erg/s/cm³
    with emissivity_field. Particle centres select pixels.

    Supply atomic_mass in g (e.g. "16 m_p") for a Gaussian thermal width
    sqrt(kT/m), combined in quadrature with instrumental_sigma. The cube
    contains integrated weights per channel in (nx, ny, nv) order. Finite
    velocity windows omit exterior flux. Zero-width lines use half-open
    channels with the last right boundary included.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import PPVCube
    >>> data = PPVCube(sky, [-20, 0, 20])(gas)
    >>> np.testing.assert_allclose(data["cube"].sum(axis=(0, 1)), [1, 1])
    """

    signature_name = "pynbodyext.properties.PPVCube"

    bins: Param[BinNDResult]
    velocity_edges: Param[Any] = Param(target_units=_SPEED)
    weight_field: str = Param.static(default="mass", kw_only=True)
    emissivity_field: str | None = Param.static(default=None, kw_only=True)
    systemic_velocity: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    instrumental_sigma: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    atomic_mass: Param[Any] = Param(default=None, target_units="g", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "velocity_edges")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to PPVCube or its Pipeline instead of bins.")
        if self.emissivity_field is not None and self.weight_field != "mass":
            raise ValueError("Choose a custom weight_field or emissivity_field.")
        for field in (self.weight_field, self.emissivity_field, self.temperature_field):
            if field is not None and (not isinstance(field, str) or not field.strip()):
                raise ValueError("Spectral field names must be nonempty strings.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve individual line-of-sight velocity channel boundaries in km/s."""
        values = super().resolve_params(runtime)
        _resolve_sequence(runtime, values, "velocity_edges", _SPEED)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Deposit particle weights in sky pixels and velocity channels with optional line broadening."""
        edges = _velocity_edges(params.velocity_edges)
        systemic = _scalar(params.systemic_velocity, _SPEED, "systemic_velocity")
        widths = _line_widths(sim, params, params.atomic_mass is not None)
        data, group = _grid(sim, particle_inputs(params.bins))
        velocity = gas_scalar(sim, "v" + data["los_axis"], _SPEED, signed=True, readonly=True, borrow_single=True)
        if systemic != 0:
            velocity = np.subtract(velocity, systemic, dtype=float)
        if params.emissivity_field is not None:
            weights = gas_volume(sim)
            weights *= gas_scalar(sim, params.emissivity_field, "erg cm^-3 s^-1", readonly=True)
            unit = "erg s^-1"
        else:
            weights, unit = scalar_weights(sim, params.weight_field, readonly=True, borrow_single=True)
        spectra = _spectral_sum(edges, velocity, widths, weights, group, params.bins.nbins)
        data.update(
            cube=SimArray(spectra.reshape(*params.bins.shape_bins, -1), unit, copy=False),
            velocity_edges=SimArray(edges, _SPEED),
            systemic_velocity=SimArray(systemic, _SPEED),
            instrumental_sigma=SimArray(params.instrumental_sigma, _SPEED),
            weight_field=params.emissivity_field or params.weight_field,
        )
        if params.atomic_mass is not None:
            data["atomic_mass"] = SimArray(params.atomic_mass, "g")
            data["temperature_field"] = params.temperature_field
        return data

    def spectrum(self, mask: np.ndarray | None = None) -> BoundPost[SimArray]:
        """Sum channel integrals across the selected spatial pixels.

        Notes
        -----
        Bind a PPVSpectrum to this calculator. A boolean mask follows
        (nx, ny) bin order. The result retains the integrated weight per
        velocity channel. For a measured mapping use ppv_spectrum instead.

        Examples
        --------
        Given a PPVCube plan, a spatial mask and gas in its velocity frame.

        >>> spectrum = plan.spectrum(mask=mask)
        >>> assert spectrum(gas).ndim == 1
        """
        return resolve_post("value.ppv_spectrum")(mask)(self)

    def position_velocity(self, axis: str | None = None, mask: np.ndarray | None = None) -> BoundPost[SimArray]:
        """Keep one named spatial axis and all velocity channels.

        Notes
        -----
        Bind PositionVelocity without evaluating the cube. True pixels of
        an (nx, ny) mask contribute their channel integrals. Sum the other
        spatial axis, keeping (n_position, n_velocity) in the weight units.
        The default keeps the first axis. Use position_velocity on saved data.

        Examples
        --------
        Given an xy PPVCube plan with four channels, gas and a boolean mask.

        >>> slit = plan.position_velocity(axis="y", mask=mask)
        >>> assert slit(gas).shape == (mask.shape[1], 4)
        """
        return resolve_post("value.position_velocity")(axis, mask)(self)
