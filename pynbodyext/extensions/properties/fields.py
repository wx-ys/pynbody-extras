"""Deposit particles on a grid or sample smoothed particle fields."""

from typing import Any

from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._deposition import deposit_fields, validate_options
from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions._shared.parameters import _freeze_points
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.kernels import sampling
from pynbodyext.kernels.grids import _points
from pynbodyext.util._particle_fields import _read
from pynbodyext.util._sph_inputs import particle_supports
from pynbodyext.util.arrays import _box_length

__all__ = ["ParticleDeposit", "SPHSample"]


@PropertyBase.dataclass
class ParticleDeposit(PropertyBase[dict[str, Any]]):
    """Distribute particle quantities on one to three distinct Cartesian bin axes.

    Select particles and choose the deposition frame upstream. The example uses
    two unit solar masses.

    Parameters
    ----------
    bins : BinND
        One to three distinct Cartesian axes in the active particle frame.
    field : str or GasSpeciesField, default "mass"
        Extensive quantity for sums or particle values for weighted means.
        A species calculator must supply a particle mass.
    method : {"ngp", "cic", "sph"}
        Use containing cells, cloud-in-cell (default) or normalized spline
        weights.
    weight_field : str or GasSpeciesField, optional
        Choose weighted means with a named particle weight or a species mass.
    field_units : str, optional
        Convert the deposited values before accumulation.
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.
    periodic : bool, default False
        Repeat the grid using its edge spans as box lengths.

    Returns
    -------
    dict
        .run(sim).value contains axes, physical edges in kpc, values, and either
        density or weight. The leading array axes follow the bin plan.

    See Also
    --------
    sample_grid : Interpolate measured fields at specified points.

    Notes
    -----
    Use method='ngp' to fill the containing bin or 'cic' to distribute
    linearly between cell centres, clamping at the outer centres. 'sph'
    uses a cubic spline of support 2h (projected on two axes), normalized
    per particle over the cells reached. Unresolved kernels fall back to
    CIC. By default only centres selected by bins contribute.
    With periodic=True all centres wrap into the grid itself as the
    periodic box, using minimum image distances. For a physical SPH render
    with external contributions and no discrete renormalization use the
    existing bins.sph_render.

    Without weight_field, values contains sums, density divides these by
    the physical cell measure. With weight_field, values contains weighted
    means and weight gives their denominator. Empty means are NaN. Arrays
    follow bin order, followed by any particle field component dimensions.
    Apply the gas selection to the deposit or its pipeline so that bins
    and computed species masses share the same particles and ordering.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ParticleDeposit
    >>> data = ParticleDeposit(sky)(gas)
    >>> np.testing.assert_allclose(data["values"].sum().in_units("Msol"), 2)
    """

    signature_name = "pynbodyext.properties.ParticleDeposit"

    bins: Param[BinNDResult]
    field: Param[str | SimArray] = Param(default="mass")
    method: str = Param.static(default="cic", kw_only=True)
    weight_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    field_units: str | None = Param.static(default=None, kw_only=True)
    smooth_field: str = Param.static(default="smooth", kw_only=True)
    periodic: bool = Param.static(default=False, kw_only=True)

    def __post_init__(self) -> None:
        validate_options(self.method, self.periodic)
        _same_frame(self.bins, "ParticleDeposit")
        check_gas_input(self.field, "mass")
        if self.weight_field is not None:
            check_gas_input(self.weight_field, "mass")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Deposit particle fields on a Cartesian grid sharing the same particle view, with optional weights."""
        bins = params.bins
        if not isinstance(bins, BinNDResult) or bins.sim is not sim or bins.model.particle_bin is None:
            raise ValueError("bins must share the same particle view.")
        return deposit_fields(
            particle_inputs(bins),
            field=params.field,
            method=params.method,
            weight_field=params.weight_field,
            field_units=params.field_units,
            smooth_field=params.smooth_field,
            periodic=params.periodic,
            scalar_only=False,
            batch=sampling._BATCH,
        )


@PropertyBase.dataclass
class SPHSample(PropertyBase[dict[str, SimArray]]):
    """Interpolate gas fields at (...,3) physical points in the current frame.

    Parameters
    ----------
    points : array-like
        Physical xyz positions with shape (..., 3).
    field : str, default "temp"
        Gas quantity to interpolate.
    point_units : str, optional
        Units for bare coordinates, default kpc.
    field_units : str, optional
        Requested output units for the field.
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.
    normalize : bool, default True
        Divide by the local sum of kernel weights.
    box_size : length, optional
        Cubic period, bare in kpc.

    Returns
    -------
    dict
        .run(sim).value contains interpolated values and dimensionless coverage at
        each point.

    See Also
    --------
    ParticleDeposit : Spread particle weights over spatial bins.

    Notes
    -----
    Each contributing particle has weight m/rho times the 3D cubic spline
    with support radius twice smooth. coverage gives the dimensionless sum
    of these weights. The normalized field is NaN without support. Choose
    normalize=False for the raw sum, e.g. sum(m W) for the density field.
    Bare positions default to kpc unless point_units is provided. The
    optional cubic box_size defaults to kpc. Periodic sampling
    uses only the nearest image of each particle.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc. Both
    have temperature 10^7 K, density 1 Msol/kpc³ and smoothing length 0.4 kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import SPHSample
    >>> out = SPHSample([[0.5, 0.5, 0.5]])(gas)
    >>> np.testing.assert_allclose(out["values"].in_units("K"), [1e7])
    """

    signature_name = "pynbodyext.properties.SPHSample"
    points: Param[Any] = Param(target_units="kpc")
    field: str = "temp"
    point_units: str | None = Param.static(default=None, kw_only=True)
    field_units: str | None = Param.static(default=None, kw_only=True)
    smooth_field: str = Param.static(default="smooth", kw_only=True)
    normalize: bool = Param.static(default=True, kw_only=True)
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)

    def __post_init__(self) -> None:
        _freeze_points(self, preserve_units=True)
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a boolean.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Sample a gas field at physical coordinates using the configured SPH smoothing lengths."""
        points = _points(params.points, 3)
        if params.point_units is not None:
            if units.has_unit(params.points):
                raise ValueError("Use point_units only for bare coordinates.")
            points = points * units.Unit(params.point_units).ratio("kpc", **sim.conversion_context())
        values, unit = _read(sim, params.field, params.field_units)
        box = None if params.box_size is None else _box_length(params.box_size)
        sampled, norm = sampling._sample_sph(
            particle_supports(sim, params.smooth_field), points.reshape(-1, 3), values, box, params.normalize
        )
        return {
            "values": SimArray(sampled.reshape(points.shape[:-1] + values.shape[1:]), unit),
            "coverage": SimArray(norm.reshape(points.shape[:-1]), "1"),
        }
