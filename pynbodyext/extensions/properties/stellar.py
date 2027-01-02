"""Measure stars as tracers of the whole active gravitational field."""

from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.stellar import StellarFeatures
from pynbodyext.analysis.stellar_features import mass_sources, measure
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.kernels.orbit_units import vectors

__all__ = ["StellarKinematics"]


@PropertyBase.dataclass
class StellarKinematics(PropertyBase[StellarFeatures]):
    """Measure equal-energy circularity and orbital features for selected stars.

    Use a galaxy mass selection with stored pos, vel, mass and stellar IDs.
    Only stars need velocities. The default potential uses all active mass
    including gas and dark matter. Narrow tracers with selection or aperture.

    Parameters
    ----------
    potential : PotentialModel or calculator, optional
        Centred total field in the original orientation. Default fits a
        spherical harmonic expansion to all active sources after centring.
        For a field calculator centre and unwrap the entire graph first.
    center : array-like or calculator, optional
        Origin in kpc, default zero.
    bulk_velocity : array-like or calculator, optional
        Rest velocity in km/s, default zero.
    axis : array-like or calculator, optional
        Directed xyz normal. Default uses net angular momentum of bound targets.
    selection : Boolean array or filter, optional
        Intersect one flag per active row with stellar membership.
    aperture : length or calculator, optional
        Inclusive spherical stellar radius in kpc, unlimited by default.
    box_size : length or calculator, optional
        Cubic period in kpc for displacements relative to center.
    id_field : str, default "iord"
        Supplied unique stellar integer key.
    formation_field : str, optional
        Stored formation coordinate. When specified exclude nonpositive rows
        from stellar targets and retain their contribution to gravity.
    formation_kind : {"time", "scale_factor"}, default "time"
        Read a cosmic time with units or a dimensionless formation scale factor.
    radii : array-like or calculator, optional
        Increasing positive circular orbit samples in kpc. Start with 1024
        logarithmic points spanning the tracers and clipped to the field by default.
        Keep all supplied knots and refine resolved radial force reversals.
    nphi : int, default 64
        Azimuth samples per ring, at least four. Resolve all angular modes.
    min_spin : float, default 0.05
        Suppress the automatic axis when |sum(m j)| / sum(m |j|) is this small.
    energy_scale : specific energy or calculator, optional
        Positive divisor in (km/s)². Defaults to the absolute minimum bound energy.

    Returns
    -------
    StellarFeatures
        Both calc(sim) and calc.run(sim).value retain identified targets,
        units, status codes, warnings and the field for orbit checks.

    See Also
    --------
    PotentialExpansion : Specify the potential basis and retained orders.
    StellarDecomposition : Classify the measured features in a graph.

    Notes
    -----
    E = Phi + v²/2 and j = r cross v. Solve Ec(R) = E on a unique
    rising branch of Phi_bar(R,0) + vc²/2, with vc² = -R mean(a_R).
    Resolve the field in one unwrapped chart. Averaging cannot make
    an inclined plane or strongly barred field support exact circles.
    Empty selections return empty arrays. Missing, escaping and unresolved
    stars keep status codes. For a star-only input supply a total model.

    Examples
    --------
    For a centred mixed-family galaxy sim,

    >>> from pynbodyext.properties import StellarKinematics
    >>> f = StellarKinematics(aperture="20 kpc", axis=(0, 0, 1))(sim)
    >>> assert len(f.ids) <= len(sim.star)
    """

    signature_name = "pynbodyext.properties.StellarKinematics"
    signature_version = 2

    potential: Param[Any] = Param(default=None)
    center: Param[Any] = Param(default=(0.0, 0.0, 0.0), kw_only=True)
    bulk_velocity: Param[Any] = Param(default=(0.0, 0.0, 0.0), kw_only=True)
    axis: Param[Any] = Param(default=None, kw_only=True)
    selection: Param[Any] = Param(default=None, kw_only=True)
    aperture: Param[Any] = Param(default=None, kw_only=True)
    box_size: Param[Any] = Param(default=None, kw_only=True)
    id_field: str = Param.static(default="iord", kw_only=True)
    formation_field: str | None = Param.static(default=None, kw_only=True)
    formation_kind: str = Param.static(default="time", kw_only=True)
    radii: Param[Any] = Param(default=None, kw_only=True)
    nphi: int = Param.static(default=64, kw_only=True)
    min_spin: float = Param.static(default=0.05, kw_only=True)
    energy_scale: Param[Any] = Param(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.potential, CalculatorBase) and self.potential.scope.filter is not None:
            raise ValueError("Select a common mass view or supply a precomputed combined potential.")
        for name in ("potential", "selection", "axis", "center", "bulk_velocity"):
            _same_frame(getattr(self, name), "StellarKinematics", name)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Check source families before allowing a field calculator to fit this view."""
        if isinstance(self.potential, CalculatorBase):
            mass_sources(runtime.sim)
        return super().resolve_params(runtime)

    def calculate(self, sim: SimSnap, params: Any = None) -> StellarFeatures:
        """Resolve the stellar sample only after specifying the common source chart."""
        if isinstance(self.potential, CalculatorBase):
            if params.box_size is not None or np.any(vectors(params.center, "kpc", "center", sim.conversion_context())):
                raise ValueError("Centre and unwrap the whole view before passing a field calculator.")
        return StellarFeatures(
            **measure(
                sim,
                potential=params.potential,
                center=params.center,
                bulk_velocity=params.bulk_velocity,
                axis=params.axis,
                selection=params.selection,
                aperture=params.aperture,
                box_size=params.box_size,
                id_field=self.id_field,
                formation_field=self.formation_field,
                formation_kind=self.formation_kind,
                radii=params.radii,
                nphi=self.nphi,
                min_spin=self.min_spin,
                energy_scale=params.energy_scale,
            )
        )
