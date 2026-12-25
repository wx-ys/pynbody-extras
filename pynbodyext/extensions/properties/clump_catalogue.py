"""Physical measurements and auditable selections on existing clump hierarchies."""

from typing import Any, cast

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.clump_catalogue import _catalogue
from pynbodyext.extensions._shared.contracts import is_measurement
from pynbodyext.extensions._shared.neighbourhood import coordinates
from pynbodyext.util._particle_fields import _physical, gas_scalar

__all__ = ["ClumpCatalogue"]


@PropertyBase.dataclass
class ClumpCatalogue(PropertyBase[dict[str, Any]]):
    """Measure all nodes of a ParticleClumps source in the same particle view.

    Parameters
    ----------
    source : ParticleClumps
        Grouping calculated on the same particle selection and frame.
    jeans : calculator, optional
        Aligned JeansAnalysis supplying local resolution estimates.
    temperature_field : str, optional
        Particle temperature field in K, default temp.
    min_count : int, default 1
        Minimum membership count.
    min_mass : mass, default 0
        Minimum group mass in solar masses.
    leaves_only : bool, default False
        Retain only terminal groups in the selection.
    require_bound : bool, default False
        Require the upstream binding test to pass.
    max_unresolved_mass_fraction : float, optional
        Upper bound on the mass fraction failing the Jeans resolution check.

    Returns
    -------
    dict
        .run(sim).value contains group IDs, masses (Msol), centres (kpc),
        velocities (km/s), selected flags, selected_count and rejection reasons.

    See Also
    --------
    grid_clump_catalogue : Summarize a segmented density grid instead.

    Notes
    -----
    Keep original one-based IDs. Apply the selected mask and sum mass only
    over disjoint nodes, e.g. leaves. Each reasons tuple lists every failed
    cut for that row. All numerical cuts are inclusive. The first member
    attaining peak density wins ties. Compact periodic groups are unwrapped
    relative to their first member and centers wrapped into the primary box.

    Volume is sum(mass/density), radius is that of an equal-volume sphere.
    Centers, temperatures and Jeans scales are mass weighted unless named
    otherwise. Velocity dispersion is the three-dimensional RMS relative
    to the bulk flow. Missing optional measurements are NaN. Only a source
    with binding=True supplies binding energies and is_bound.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ClumpCatalogue, ParticleClumps
    >>> groups = ParticleClumps("1.1 kpc")
    >>> table = ClumpCatalogue(source=groups)(gas)
    >>> np.testing.assert_allclose(table["mass"], [2])
    >>> assert table["selected_count"] == 1
    """

    signature_name = "pynbodyext.properties.ClumpCatalogue"
    source: Param[Any]
    jeans: Param[Any] = Param(default=None, kw_only=True)
    temperature_field: str | None = Param.static(default="temp", kw_only=True)
    min_count: int = Param.static(default=1, kw_only=True)
    min_mass: Param[Any] = Param(default=0.0, target_units="Msol", kw_only=True)
    leaves_only: bool = Param.static(default=False, kw_only=True)
    require_bound: bool = Param.static(default=False, kw_only=True)
    max_unresolved_mass_fraction: float | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not is_measurement(self.source, "ParticleClumps") or (
            self.jeans is not None and not is_measurement(self.jeans, "JeansAnalysis")
        ):
            raise ValueError("Supply ParticleClumps and optionally JeansAnalysis.")
        for node in (self.source, self.jeans):
            if node is not None and (node.scope.transforms or node.scope.filter is not None):
                raise ValueError("Apply filters and transforms to ClumpCatalogue or its Pipeline.")
        if self.temperature_field is not None and (
            not isinstance(self.temperature_field, str) or not self.temperature_field.strip()
        ):
            raise ValueError("Supply a nonempty temperature_field or None.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Recover the grouping box size in kpc when the source specifies it but its result omits it."""
        values = super().resolve_params(runtime)
        # Only older periodic trees lack the resolved box. Resolve their
        # original parameter without mutating a shared or stored result.
        source = cast("Any", self.source)
        if source.box_size is not None and "box_size" not in values["source"]:
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "source", "box_size"))
            box = resolve_value_for(resolver, source.box_size, field_name="pos")
            if box is not None:
                scale = runtime.sim["pos"].units.ratio("kpc", **runtime.sim.conversion_context())
                values["source"] = {**values["source"], "box_size": SimArray(box * scale, "kpc")}
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure particle groups on the original selection and flag groups passing the catalogue cuts."""
        groups = params.source
        density_field = cast("Any", self.source).density_field
        box = float(groups["box_size"].in_units("kpc")) if "box_size" in groups else None
        xyz, scale = coordinates(sim, None)
        xyz = xyz * scale
        if box is not None:
            xyz %= box
        mass = gas_scalar(sim, "mass", "Msol")
        fields = set(sim.keys()).union(sim.loadable_keys())
        density = gas_scalar(sim, density_field, "Msol kpc^-3") if density_field in fields else None
        volume = (
            None if density is None else np.divide(mass, density, out=np.full(len(mass), np.nan), where=density > 0)
        )
        vel = _physical(sim, "vel", "km s^-1") if "vel" in fields and units.has_unit(sim["vel"]) else None
        temp = gas_scalar(sim, params.temperature_field, "K") if params.temperature_field in fields else None
        return _catalogue(
            groups,
            groups["labels"],
            xyz,
            mass,
            density=density,
            volume=volume,
            velocity=vel,
            temperature=temp,
            jeans=params.jeans,
            box=box,
            min_count=params.min_count,
            min_mass=params.min_mass,
            leaves_only=params.leaves_only,
            require_bound=params.require_bound,
            max_unresolved_mass_fraction=params.max_unresolved_mass_fraction,
        )
