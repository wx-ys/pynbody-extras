"""Gravitational torque decompositions on live particle selections."""

from typing import Any, TypeVar

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.torque import TORQUE, TorqueResult, _sum_xyz
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels._orbit_units import ACCELERATION, ENERGY

from ._torque import Selection, _GravityBase, tracking

__all__ = ["GravitationalTorque", "TorqueMatrix"]

_T = TypeVar("_T", bound=Measurement)


class _TorqueOptions:
    """Append reporting parameters after solver options in the original signature."""

    allow_overlap: bool = Param.static(default=False, kw_only=True)
    check: int = Param.static(default=0, kw_only=True)


class _TorqueBase(_GravityBase[_T], _TorqueOptions):
    """Only separate torque columns may explicitly allow duplicate sources."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.allow_overlap, bool):
            raise ValueError("allow_overlap must be Boolean.")


@PropertyBase.dataclass
class GravitationalTorque(_TorqueBase[TorqueResult]):
    """Measure accelerations and signed gravitational torques from named sources.

    Parameters
    ----------
    sources : mapping or sequence, optional
        Map labels to family names, "all", Boolean masks, filters, potential
        calculators or PotentialModel values. A family sequence uses the family
        names as labels. By default split the active view by its present families.
    target : selector, default "all"
        Family, Boolean mask or filter on the same active view. May overlap a source.
    id_field : str, optional
        Record unique target IDs and physical velocities for a later time budget.
    center : array-like or calculator, optional
        Origin in physical kpc, default (0, 0, 0). Models use input coordinates.
    axis : array-like or calculator, optional
        Nonzero reference direction, default +z. Positive torque increases
        angular momentum along this axis.
    softening : length, field, mapping, array-like or calculator, default 0
        Frozen length in kpc or one per family or active particle. Use max of each pair.
        Zero is Newtonian. For a spline supply the full support radius.
    kernel : {"plummer", "spline"}, default "plummer"
        Softening law for particle sources.
    method : str, default "tree"
        Particle solver. Use direct, tree or fmm in a local chart. Ewald,
        tree_ewald, fmm_ewald, pm, p3m, treepm and fmmpm require an
        explicit periodic box. Fitted models retain their own law.
    theta : float, default 0.5
        Finite nonnegative opening angle, capped at one. Zero opens all cells.
    leaf_capacity : int, default 8
        Requested number of particles per tree leaf.
    multipole_order : int, default 3
        Far-field order from 0 to 5. FMM and screened walks require at least 2.
    box_size : length or calculator, optional
        Cubic period in kpc. Use the nearest image for the lever arm.
        Direct uses minimum images. Tree and fmm require a compact chart.
        Periodic solvers repeat the supplied sources and remove their mean.
    mesh : int, default 64
        Cells per side for mesh methods.
    assignment : str, default "tsc"
        Matched deposition and sampling with ngp, cic, tsc or pcs.
    interlace : bool, default False
        Average the mesh solution over two half-cell offsets.
    split_scale : length or calculator, optional
        Gaussian split length in kpc. Omit to use the solver default.
    threads : int, default 0
        Worker count for particle gravity. Zero uses available workers.
    allow_overlap : bool, default False
        Allow shared rows between source groups and report their count.
    check : int, default 0
        Check direct or periodic Ewald references on a sample without
        replacement with seed zero. Smooth sources require a separate reference.

    Returns
    -------
    TorqueResult
        Both calc(sim) and calc.run(sim).value return physical vectors in
        (source, target, xyz) order, projected components, totals, coverage
        and optional error samples.

    See Also
    --------
    TorqueMatrix : Reduce directly by target group.
    TorqueProfile : Sum a result in radial bins.
    TorqueMap : Project the result along the reference axis.

    Notes
    -----
    Specific torque is r cross a, in (km/s)². Multiply by target mass in
    Msol for torque. Exclude the same source row only. A fitted potential
    includes all fitted contributors and has no particle exclusion. An outer
    filter restricts both catalogues. Only the target setting narrows the
    receiving group alone. Supply physical or convertible pos and mass.
    No velocity or frame acceleration term is added to gravity.

    Examples
    --------
    Use a snapshot sim containing gas and stars with the native solver built.

    >>> from pynbodyext.properties import GravitationalTorque
    >>> t = GravitationalTorque(["star"], target="gas", softening="100 pc")(sim)
    >>> assert t.torque.shape == (1, len(sim.gas), 3)
    """

    signature_name = "pynbodyext.properties.GravitationalTorque"
    signature_version = 2

    target: Param[Any] = Param(default="all", kw_only=True)
    id_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.id_field is not None and (not isinstance(self.id_field, str) or not self.id_field.strip()):
            raise ValueError("id_field must name an integer field.")
        if isinstance(self.target, CalculatorBase) and self.target.scope.transforms:
            raise ValueError("Apply transforms to the torque measurement.")

    def calculate(self, sim: SimSnap, params: Any = None) -> TorqueResult:
        """Compute per-particle accelerations, specific torques and extensive torques."""
        data = Selection(sim, params, matrix=False)
        ids = velocity = None
        if self.id_field is not None:
            ids, velocity = tracking(sim, data.rows, self.id_field)
        acc = np.empty((len(data.sources), len(data.rows), 3))
        overlap = np.empty(len(data.sources), dtype=int)
        for j, name in enumerate(data.sources):
            acc[j], counts = data.acceleration(name)
            overlap[j] = counts[0]
        specific = np.cross(data.r, acc)
        torque = specific * data.m[None, :, None]
        total = _sum_xyz(torque)
        return TorqueResult(
            **data.info,
            indices=data.rows,
            overlap=overlap,
            mass=SimArray(data.m, "Msol"),
            position=SimArray(data.r, "kpc"),
            ids=ids,
            id_field=self.id_field,
            velocity=velocity,
            acceleration=SimArray(acc, ACCELERATION),
            specific=SimArray(specific, ENERGY),
            specific_projected=SimArray(specific @ data.axis, ENERGY),
            torque=SimArray(torque, TORQUE),
            total=SimArray(total, TORQUE),
            projected=SimArray(torque @ data.axis, TORQUE),
            total_projected=SimArray(total @ data.axis, TORQUE),
        )


@PropertyBase.dataclass
class TorqueMatrix(_TorqueBase[Measurement]):
    """Measure the torque and force on each target group from each source group.

    Parameters
    ----------
    sources : mapping or sequence, optional
        Named family, mask, filter or smooth sources as in GravitationalTorque.
        Defaults to the particle families present in the active view.
    targets : mapping or sequence, optional
        Named particle selectors. Defaults to the same particle groups as sources.
        Supply targets explicitly for a smooth source.
    center : array-like or calculator, optional
        Common origin in kpc, default (0, 0, 0).
    axis : array-like or calculator, optional
        Nonzero projection direction, default +z.
    softening : length, field, mapping, array-like or calculator, default 0
        One shared length or one per family or active particle in kpc. Pair length is
        the maximum. Zero is Newtonian. Use full spline support radii.
    kernel : {"plummer", "spline"}, default "plummer"
        Pair force law for particles.
    method : str, default "tree"
        Particle solver. Use direct, tree or fmm in a local chart. Ewald,
        tree_ewald, fmm_ewald, pm, p3m, treepm and fmmpm require an
        explicit periodic box. Fitted models retain their own law.
    theta : float, default 0.5
        Finite nonnegative opening angle, capped at one. Zero opens all cells.
    leaf_capacity : int, default 8
        Requested number of particles per tree leaf.
    multipole_order : int, default 3
        Far-field order from 0 to 5. FMM and screened walks require at least 2.
    box_size : length or calculator, optional
        Cubic period in kpc. Use the nearest image for the lever arm.
        Direct uses minimum images. Tree and fmm require a compact chart.
        Periodic solvers repeat the supplied sources and remove their mean.
    mesh : int, default 64
        Cells per side for mesh methods.
    assignment : str, default "tsc"
        Matched deposition and sampling with ngp, cic, tsc or pcs.
    interlace : bool, default False
        Average the mesh solution over two half-cell offsets.
    split_scale : length or calculator, optional
        Gaussian split length in kpc. Omit to use the solver default.
    threads : int, default 0
        Native worker count. Zero uses available workers.
    allow_overlap : bool, default False
        Permit and report overlap within either catalogue.
    check : int, default 0
        Check up to this many targets against direct or Ewald sums with seed zero from
        the union. Results include vector force and torque errors.

    Returns
    -------
    Measurement
        Both calc(sim) and calc.run(sim).value yield torque (target, source, xyz)
        in Msol (km/s)², force in Msol (km/s)²/kpc, signed projections, overlap
        counts, completeness, and reciprocal diagnostics on matching catalogues.

    See Also
    --------
    GravitationalTorque : Retain individual particle contributions.

    Notes
    -----
    Each particle source requires one solve on the union of target rows. The
    defect adds each entry to its reciprocal, matching groups by membership.
    The reciprocal_rows array maps source columns to corresponding target rows.
    Normalize its magnitude by the sum of unsigned particle torques in both
    directions. A zero scale has undefined relative error. Strict conservation
    requires a common chart, symmetric central interactions and full coverage.
    A tree approximation may leave a nonzero defect.

    Examples
    --------
    Use a small snapshot sim containing only stars and dark matter.

    >>> from pynbodyext.properties import TorqueMatrix
    >>> exchange = TorqueMatrix(["star", "dm"], method="direct", softening=0.1)(sim)
    >>> assert exchange.defect.shape == (2, 2, 3)
    """

    signature_name = "pynbodyext.properties.TorqueMatrix"
    signature_version = 2
    targets: Param[Any] = Param(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> Measurement:
        """Reduce one source at a time, without imposing reciprocal forces or torques."""
        data = Selection(sim, params, matrix=True)
        shape = (len(data.targets), len(data.sources))
        torque = np.empty((*shape, 3))
        force = np.empty_like(torque)
        scale = np.empty(shape)
        overlap = np.empty(shape, dtype=int)
        for j, name in enumerate(data.sources):
            a, overlap[:, j] = data.acceleration(name)
            f = a * data.m[:, None]
            tau = np.cross(data.r, a) * data.m[:, None]
            for i, group in enumerate(data.groups):
                moment = tau[group]
                torque[i, j] = _sum_xyz(moment)
                force[i, j] = _sum_xyz(f[group])
                scale[i, j] = np.linalg.norm(moment, axis=1).sum()
        rows = data.reciprocal_rows()
        defect = relative = force_defect = None
        if rows is not None:
            reciprocal = rows[None, :], np.argsort(rows)[:, None]
            residual = torque + torque[reciprocal]
            force_defect = SimArray(force + force[reciprocal], "Msol " + ACCELERATION)
            defect = SimArray(residual, TORQUE)
            denom = scale + scale[reciprocal]
            relative = np.divide(np.linalg.norm(residual, axis=-1), denom, out=np.full(shape, np.nan), where=denom > 0)
        exact = self.method == "direct" or (self.method in ("tree", "fmm") and self.theta == 0)
        return Measurement(
            **data.info,
            targets=tuple(data.targets),
            overlap=overlap,
            target_count=np.array([len(g) for g in data.groups]),
            target_mass=SimArray([data.m[g].sum() for g in data.groups], "Msol"),
            force=SimArray(force, "Msol " + ACCELERATION),
            torque=SimArray(torque, TORQUE),
            projected=SimArray(torque @ data.axis, TORQUE),
            unsigned=SimArray(scale, TORQUE),
            defect=defect,
            relative_defect=relative,
            complete=data.complete,
            reciprocal_rows=rows,
            force_defect=force_defect,
            conservation_expected=bool(rows is not None and data.complete and exact and data.info["compact"]),
        )
