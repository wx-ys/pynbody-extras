"""Fit a detached potential on the current particle selection and reference frame."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.adaptive import fit_adaptive_potential
from pynbodyext.analysis.potential import PotentialModel, check_kernel, fit_cylindrical_potential, fit_potential
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.runtime import CalcRuntime
from pynbodyext.kernels import _cylindrical
from pynbodyext.kernels._scf import orders
from pynbodyext.kernels.field_diagnostics import DENSITY, TIDAL, normalize_limits, reference_limits
from pynbodyext.kernels.orbit_units import ACCELERATION, ENERGY, physical, vectors
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["PotentialExpansion", "CylindricalExpansion", "AdaptiveExpansion"]


@PropertyBase.dataclass
class PotentialExpansion(PropertyBase[PotentialModel]):
    """Project a centred particle selection onto spherical potential basis functions.

    Parameters
    ----------
    scale_radius : length or calculator, optional
        Positive kpc scale. By default match the selected half-mass radius.
    basis : {"hernquist", "plummer"}, default "hernquist"
        Use a central density cusp or a finite-density core.
    nmax : int, default 8
        Maximum radial order, inclusive, from 0 to 64.
    lmax : int, default 4
        Maximum spherical harmonic degree, inclusive, from 0 to 16.
    symmetry : {"none", "axisymmetric", "axisymmetric_even", "triaxial"}, default "none"
        Keep all modes, only m=0, only m=0 with even degree, or only modes
        even in each coordinate.

    Returns
    -------
    PotentialModel
        Both calc(sim) and calc.run(sim).value yield a reusable model in physical
        kpc, Msol and km/s without references to the snapshot.

    See Also
    --------
    fit_potential : Fit arrays or a snapshot directly.
    OrbitIntegration : Integrate initial conditions in the measured field.

    Notes
    -----
    Supply pos and mass with units in a centred, unwrapped frame. The expansion
    uses every selected particle and requires positive total mass. High orders
    can resolve particle noise.

    Examples
    --------
    For a centred snapshot named sim with nonzero total mass, retain the monopole.

    >>> from pynbodyext.properties import PotentialExpansion
    >>> field = PotentialExpansion(scale_radius=2, nmax=0, lmax=0)(sim)
    >>> assert field.acceleration([3, 0, 0])[0] < 0
    """

    signature_name = "pynbodyext.properties.PotentialExpansion"
    signature_version = 1

    scale_radius: Param[Any] = Param(default=None)
    basis: str = Param.static(default="hernquist", kw_only=True)
    nmax: int = Param.static(default=8, kw_only=True)
    lmax: int = Param.static(default=4, kw_only=True)
    symmetry: str = Param.static(default="none", kw_only=True)

    def __post_init__(self) -> None:
        orders(self.nmax, self.lmax, self.symmetry, self.basis)

    def calculate(self, sim: SimSnap, params: Any = None) -> PotentialModel:
        """Fit the selected snapshot, retaining only the coefficient model."""
        return fit_potential(
            sim,
            scale_radius=params.scale_radius,
            nmax=self.nmax,
            lmax=self.lmax,
            symmetry=self.symmetry,
            basis=self.basis,
        )


@PropertyBase.dataclass
class CylindricalExpansion(PropertyBase[PotentialModel]):
    """Measure a disk potential on a cylindrical grid in the current selection.

    Parameters
    ----------
    radii, heights : array-like
        Increasing physical knots in kpc, at least four per axis. Start the
        radial grid at zero and span both sides of the midplane in height.
    softening : length
        Positive length in kpc. For the cubic spline use the full support radius.
    kernel : {"plummer", "spline"}, default "plummer"
        Particle softening law for gravity sampling.
    mmax : int, default 4
        Highest retained azimuthal order, at most 128.
    nphi : int, default 32
        Uniform angles per ring, strictly greater than twice mmax.
    method : {"direct", "tree", "fmm"}, optional
        Isolated particle sampler. By default use direct at zero opening
        angle and tree at positive angles.
    theta : float, optional
        Opening angle. Defaults to 0.5 for an explicit tree or fmm and
        zero otherwise. Zero opens all cells.
    multipole_order : int, default 3
        Derivative order for the tree (0–5) or FMM (2–5).
    threads : int, default 0
        Number of workers for gravity sampling. Zero uses available workers.

    Returns
    -------
    PotentialModel
        Both calc(sim) and calc.run(sim).value return a detached field in
        kpc and km/s. Targets must remain inside the fitted grid.

    See Also
    --------
    PotentialExpansion : Fit a spherical basis to a separate mass component.
    fit_cylindrical_potential : Fit a disk directly on arrays or a snapshot.

    Notes
    -----
    Supply a centred disk in the xy plane. Fitting requires native gravity.
    The stored field contains azimuthal coefficients and physical grid knots.

    Examples
    --------
    Use a centred disk snapshot named sim.

    >>> from pynbodyext.properties import CylindricalExpansion
    >>> calc = CylindricalExpansion([0, 1, 2, 3], [-2, -1, 0, 1, 2], 0.5)
    >>> assert calc(sim).acceleration([2, 0, 0]).shape == (3,)
    """

    signature_name = "pynbodyext.properties.CylindricalExpansion"

    radii: Any
    heights: Any
    softening: Any
    kernel: str = Param.static(default="plummer", kw_only=True)
    mmax: int = Param.static(default=4, kw_only=True)
    nphi: int = Param.static(default=32, kw_only=True)
    method: str | None = Param.static(default=None, kw_only=True)
    theta: float | None = Param.static(default=None, kw_only=True)
    multipole_order: int = Param.static(default=3, kw_only=True)
    threads: int = Param.static(default=0, kw_only=True)

    def __post_init__(self) -> None:
        check_kernel(self.kernel)
        _, theta, order = _cylindrical.sampling(self.method, self.theta, self.multipole_order)
        r, z, *config = _cylindrical.settings(
            self.radii, self.heights, self.softening, self.mmax, self.nphi, theta, self.threads
        )
        names = ("radii", "heights", "softening", "mmax", "nphi", "theta", "threads", "multipole_order")
        for name, value in zip(names, (tuple(r.tolist()), tuple(z.tolist()), *config, order), strict=True):
            setattr(self, name, value)
            record_init_value(self, name, value)
        # Preserve the original omitted-angle key and the visible zero.
        # On an explicit tree or FMM a zero is distinct from omission.
        if self.method is None and theta == 0:
            record_init_value(self, "theta", None)

    def calculate(self, sim: SimSnap, params: Any = None) -> PotentialModel:
        """Sample the selected softened field and retain its harmonic grid."""
        return fit_cylindrical_potential(
            sim,
            radii=self.radii,
            heights=self.heights,
            softening=self.softening,
            kernel=self.kernel,
            mmax=self.mmax,
            nphi=self.nphi,
            theta=self.theta,
            method=self.method,
            multipole_order=self.multipole_order,
            threads=self.threads,
        )


def _literal(value: Any, name: str = "") -> Any:
    """Own the complete numerical input, including arrays above the signature inline limit."""
    if isinstance(value, CalculatorBase):
        if name != "selection" or value.scope.transforms:
            raise ValueError("Only component selections may use nested calculators in the common frame.")
    if value is not None and name in ("scale_radius", "softening", "radii", "heights", "step"):
        if np.ndim(value) == 0:
            return scalar_in_units(value, "kpc", name)
        value = physical(value, "kpc", name)
    if name == "force_floor":
        return scalar_in_units(value, ACCELERATION, name)
    if value is not None and name == "reference":
        if not isinstance(value, (list, tuple)) or not 2 <= len(value) <= 4:
            raise ValueError("Supply numerical reference arrays for recipe replay.")
        units = (ENERGY, ACCELERATION, DENSITY, TIDAL)
        return tuple(_literal(physical(a, u, name)) for a, u in zip(value, units[: len(value)], strict=True))
    if isinstance(value, Mapping):
        return {k: _literal(v, "" if name == "components" else k) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        if np.ma.is_masked(value):
            raise ValueError("A masked candidate or selection is not supported.")
        value = value.tolist()
    if isinstance(value, (tuple, list)):
        return tuple(_literal(v) for v in value)
    if isinstance(value, np.generic):
        value = value.item()
    return value


def _ordered_targets(targets: Any) -> Any:
    if targets is None or isinstance(targets, str):
        return targets
    if isinstance(targets, CalculatorBase):
        if targets.scope.transforms:
            raise ValueError("Apply transforms around the entire adaptive measurement.")
        return targets
    if isinstance(targets, Mapping):
        return tuple((k, _literal(vectors(v, "kpc", "targets"))) for k, v in targets.items())
    if (
        isinstance(targets, tuple)
        and targets
        and isinstance(targets[0], tuple)
        and targets[0]
        and isinstance(targets[0][0], str)
    ):
        if len(dict(targets)) != len(targets):
            raise ValueError("Use distinct names for target regions.")
        return targets
    return _literal(vectors(targets, "kpc", "targets"))


def _unpack_targets(value: Any) -> Any:
    if isinstance(value, tuple) and value and isinstance(value[0], tuple) and value[0] and isinstance(value[0][0], str):
        return dict(value)
    return value


@PropertyBase.dataclass
class AdaptiveExpansion(PropertyBase[PotentialModel]):
    """Select and validate a gravitational field on the active mass selection.

    Parameters
    ----------
    targets : array-like, mapping, str or calculator, optional
        Cartesian (..., 3) kpc positions, named regions or one of core, bar,
        disk, halo and auto. Default to all four at the selected weighted half-mass scale.
    softening : length or array-like, optional
        Positive kpc length or one per active particle for the reference. Each
        cylindrical component requires a common length.
    goal : {"particles", "smooth"}, default "particles"
        Compare to the softened particle field or an independent supplied field.
    reference : tuple, optional
        Smooth reference arrays in selection then validation order, as in
        potential_quality. Use numerical values for portable recipe replay.
    validation : array-like, mapping or calculator, optional
        Additional disjoint physical kpc positions for the final fit only.
    candidates : str, mapping or sequence, default "auto"
        Auto, scf, cylindrical, or fixed settings from fit_adaptive_potential.
        Auto represents an exactly central Plummer-softened point mass by
        the corresponding analytic monopole.
    components : mapping, optional
        Map names to settings containing selection, a family name, Boolean
        mask or filter. Override weight, candidates, softening or kernel.
    limits : mapping, optional
        P95 error limits by metric or region. Default force 0.05 and
        tangential 0.25, also applied to m=2 on resolved rings.
    max_candidates : int, default 48
        Maximum scheduled combinations.
    max_terms : int, optional
        Maximum retained real coefficients per combined model.
    evaluations : int, default 100000
        Expected target evaluations for the cost comparison.
    protect : sequence, default (1, 2)
        Azimuthal orders m or SCF triples (n, l, m) exempt from shrinkage.
    bootstrap : int, default 0
        Poisson draws, 2 through 256. Each draw repeats grid sampling.
        Zero uses SCF influence covariance only.
    seed : int, default 0
        Nonnegative first seed for components in sorted name order.
    kernel : {"plummer", "spline"}, default "plummer"
        Particle force law. The spline length is the full support radius.
    reference_theta : float or "auto", default 0
        Direct sum at zero, tree opening angle up to one otherwise. Auto
        calibrates on the selection audit for more than 25,000 sources,
        using direct summation when no tree opening passes.
    multipole_order : int, default 3
        Shared tree derivative order from zero through five.
    reference_checks : int, default 4
        Maximum shell sums per region of each sample, including validation.
    reference_limit : float or mapping, default 0.01
        Allowed P95 vector error per region of the reference solver. A mapping
        can add component or angular limits. Use full rings for m1 and m2.
    force_floor : acceleration, default 0
        Minimum resolved force in (km/s)²/kpc.
    step : length, optional
        Kpc stencil spacing for derivative diagnostics, local by default.
    threads : int, default 1
        Gravity worker count, zero for solver default.
    frame : str, default "input"
        Name for the supplied origin and axes. No transformation is implicit.

    Returns
    -------
    PotentialModel
        Both calc(sim) and calc.run(sim).value include the fitted coefficients
        and quality record. An exhausted budget can return a failed decision.

    See Also
    --------
    PotentialExpansion : Use a fixed spherical recipe.
    CylindricalExpansion : Fix all harmonic grid settings.
    PotentialQuality : Replay a saved field comparison.

    Notes
    -----
    Use physical positions and masses in one centred, unwrapped chart.
    Orient the disk in xy. A same-source force test measures neither the
    noise of independent realizations nor orbital fidelity over time.
    The gravity solver is required for the particle goal and grid sampling.

    Examples
    --------
    For a centred snapshot named sim, compare both radial bases.

    >>> from pynbodyext.properties import AdaptiveExpansion
    >>> fit = AdaptiveExpansion("disk", softening="200 pc", candidates="scf")(sim)
    >>> assert fit.quality["selected"] in fit.quality["pareto"]
    """

    signature_name = "pynbodyext.properties.AdaptiveExpansion"
    signature_version = 1

    targets: Param[Any] = Param(default=None)
    softening: Any = Param.static(default=None, kw_only=True)
    goal: str = Param.static(default="particles", kw_only=True)
    reference: Any = Param.static(default=None, kw_only=True)
    validation: Param[Any] = Param(default=None, kw_only=True)
    candidates: Any = Param.static(default="auto", kw_only=True)
    components: Param[Any] = Param(default=None, kw_only=True)
    limits: Any = Param.static(default=None, kw_only=True)
    max_candidates: int = Param.static(default=48, kw_only=True)
    max_terms: int | None = Param.static(default=None, kw_only=True)
    evaluations: int = Param.static(default=100000, kw_only=True)
    protect: Any = Param.static(default=(1, 2), kw_only=True)
    bootstrap: int = Param.static(default=0, kw_only=True)
    seed: int = Param.static(default=0, kw_only=True)
    kernel: str = Param.static(default="plummer", kw_only=True)
    reference_theta: float | str = Param.static(default=0.0, kw_only=True)
    multipole_order: int = Param.static(default=3, kw_only=True)
    reference_checks: int = Param.static(default=4, kw_only=True)
    reference_limit: Any = Param.static(default=0.01, kw_only=True)
    force_floor: Any = Param.static(default=0.0, kw_only=True)
    step: Any = Param.static(default=None, kw_only=True)
    threads: int = Param.static(default=1, kw_only=True)
    frame: str = Param.static(default="input", kw_only=True)

    def __post_init__(self) -> None:
        if self.goal not in ("particles", "smooth") or (self.goal == "smooth") != (self.reference is not None):
            raise ValueError("A numerical reference is required only for the smooth goal.")
        as_integer(self.max_candidates, "max_candidates")
        thresholds = reference_limits(self.reference_limit)
        if isinstance(self.reference_limit, Mapping):
            self.reference_limit = thresholds
            record_init_value(self, "reference_limit", self.reference_limit)
        check_kernel(self.kernel)
        for name in (
            "targets",
            "validation",
            "reference",
            "components",
            "candidates",
            "limits",
            "softening",
            "protect",
            "force_floor",
            "step",
        ):
            value = getattr(self, name)
            if name in ("targets", "validation"):
                value = _ordered_targets(value)
            elif name == "limits":
                value = normalize_limits(value)
            else:
                value = _literal(value, name)
            setattr(self, name, value)
            record_init_value(self, name, value)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve nested filters in this active view before testing membership."""
        values = super().resolve_params(runtime)
        if values["components"] is not None:
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "components"))
            mapped = {}
            for name, config in values["components"].items():
                if not isinstance(config, Mapping) or "selection" not in config:
                    raise ValueError("Supply each component's selection.")
                mapped[name] = {**config, "selection": resolve_value_for(resolver, config["selection"])}
            values["components"] = mapped
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> PotentialModel:
        """Fit one field while retaining all physical choices in the recipe."""
        return fit_adaptive_potential(
            sim,
            targets=_unpack_targets(params.targets),
            softening=self.softening,
            goal=self.goal,
            reference=self.reference,
            validation=_unpack_targets(params.validation),
            candidates=self.candidates,
            components=params.components,
            limits=self.limits,
            max_candidates=self.max_candidates,
            max_terms=self.max_terms,
            evaluations=self.evaluations,
            protect=self.protect,
            bootstrap=self.bootstrap,
            seed=self.seed,
            kernel=self.kernel,
            reference_theta=self.reference_theta,
            multipole_order=self.multipole_order,
            reference_checks=self.reference_checks,
            reference_limit=self.reference_limit,
            force_floor=self.force_floor,
            step=self.step,
            threads=self.threads,
            frame=self.frame,
        )
