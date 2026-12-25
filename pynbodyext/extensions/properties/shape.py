"""Mass-weighted shapes and kinetic support in the supplied particle frame."""

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._radial import _radial_groups
from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.kernels.vectors import _direction
from pynbodyext.util._integers import as_integer
from pynbodyext.util._particle_fields import gas_scalar
from pynbodyext.util.deps import _native_symbol

__all__ = ["EllipsoidProfile", "KappaCo"]


def _vectors(sim: SimSnap, name: str, target: str) -> np.ndarray:
    # Only ratios are needed below. Validate the dimensions without scaling
    # unusually large or small particle data out of floating-point range.
    field = sim[name]
    field.units.ratio(target, **sim.conversion_context())
    values = np.asarray(field)
    if values.shape != (len(sim), 3) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must supply one finite real vector per particle.")
    return np.asarray(values, dtype=float)


@PropertyBase.dataclass
class KappaCo(PropertyBase[float]):
    """Measure the prograde fraction of kinetic energy about a supplied axis.

    Parameters
    ----------
    reference : array-like or calculator, default (0.0, 0.0, 1.0)
        Finite nonzero direction or angular momentum in the measurement frame.

    Returns
    -------
    float
        ``.run(sim).value`` returns a dimensionless energy fraction.

    See Also
    --------
    KappaRot : Include both senses of azimuthal motion.

    Notes
    -----
    Sum m v_phi² for positive projected angular momentum and divide by
    sum(m |v|²) for the full selection. Centre positions and remove bulk
    motion first. On-axis particles contribute only to the denominator.
    A vanishing kinetic energy gives NaN.

    Examples
    --------
    Use stars on circular prograde xy orbits with no bulk velocity.

    >>> from pynbodyext.properties import KappaCo
    >>> import numpy as np
    >>> kappa = KappaCo()(stars)
    >>> assert np.isclose(kappa, 1)
    """

    signature_name = "pynbodyext.properties.KappaCo"

    reference: Param[ArrayLike] = Param(default=(0.0, 0.0, 1.0))

    def __post_init__(self) -> None:
        if isinstance(self.reference, CalculatorBase) and self.reference.scope.transforms:
            raise ValueError("Apply transforms to KappaCo or its Pipeline instead of the reference.")

    def calculate(self, sim: SimSnap, params: Any = None) -> float:
        """Compute the kinetic energy fraction in prograde azimuthal motion about the reference axis."""
        if units.has_unit(params.reference) and not params.reference.units.is_dimensionless():
            try:
                params.reference.units.ratio("Msol kpc km s^-1", **sim.conversion_context())
            except units.UnitsException:
                params.reference.units.ratio("kpc km s^-1", **sim.conversion_context())
        axis = _direction(params.reference)
        xyz = _vectors(sim, "pos", "kpc")
        vel = _vectors(sim, "vel", "km s^-1")
        mass = gas_scalar(sim, "mass", "Msol")
        valid = mass > 0
        if not valid.any():
            return float("nan")
        xyz, vel, mass = xyz[valid], vel[valid], mass[valid]
        # Scale before squaring. The common factors cancel in the ratio.
        speed = np.abs(vel).max()
        if speed == 0:
            return float("nan")
        vel /= speed
        mass /= mass.max()
        scale = np.max(np.abs(xyz), axis=1, keepdims=True)
        np.divide(xyz, scale, out=xyz, where=scale > 0)
        tangent = np.cross(axis, xyz)
        radius = np.hypot.reduce(tangent, axis=1)
        off_axis = radius > 8 * np.finfo(float).eps
        azimuthal = np.einsum("ij,ij->i", tangent[off_axis], vel[off_axis]) / radius[off_axis]
        prograde = mass[off_axis] @ np.maximum(azimuthal, 0.0) ** 2
        total = mass @ np.einsum("ij,ij->i", vel, vel)
        return min(float(prograde / total), 1.0) if total > 0 else float("nan")


def _native_selector() -> Callable[..., np.ndarray | None] | None:
    """Use the NumPy selector when the native kernel is unavailable."""
    return _native_symbol("ellipsoid_indices")


def _fit_shell(xyz: np.ndarray, mass: np.ndarray, index: int, params: Any, result: dict[str, Any]) -> None:
    bins = params.bins
    low, high = float(bins.mins[index]), float(bins.maxs[index])
    closed = index == bins.nbins - 1 and bins.axes[0].include_rightmost
    frame = np.eye(3)
    ratios = np.ones(3)
    select = _native_selector()
    for iteration in range(1, params.max_iterations + 1):
        factor = np.cbrt(ratios.prod()) if params.shell == "volume" else 1.0
        selected = select(xyz, frame, ratios, low, high, factor) if select is not None else None
        if selected is None:
            # The native selector declines ambiguous edges. Replay the whole
            # matrix operation so even the BLAS reduction order stays the same.
            xyz = np.ascontiguousarray(xyz)
            radius = np.hypot.reduce((xyz @ frame) / ratios, axis=1)
            if params.shell == "volume":
                radius *= factor
            selected = (radius >= low) & ((radius <= high) if closed else (radius < high))
            count = int(np.count_nonzero(selected))
        else:
            count = len(selected)
        result["count"][index] = count
        result["iterations"][index] = iteration
        if count < params.min_particles:
            return
        x = xyz[selected]
        w = mass[selected]
        del selected
        scale = np.max(np.abs(x))
        if scale == 0:
            return
        # Singular values of the weighted position matrix are proportional
        # to the axes, without squaring the condition number of a thin shell.
        x /= scale
        x *= np.sqrt(w / w.max())[:, None]
        # Release the unused N by 3 matrix of left singular vectors immediately.
        lengths, vt = np.linalg.svd(x, full_matrices=False)[1:]
        if lengths[-1] <= 8 * np.finfo(float).eps * lengths[0]:
            return
        new = lengths / lengths[0]
        basis = vt.T
        # Compare BOTH ratios and the ellipsoid orientation. In a degenerate
        # eigenspace the shape matrix is invariant to the choice of basis.
        delta = (basis * new) @ basis.T - (frame * ratios) @ frame.T
        if np.max(np.abs(new / ratios - 1)) <= params.tolerance and np.linalg.norm(delta) <= params.tolerance:
            result["b_over_a"][index], result["c_over_a"][index] = new[1:]
            result["converged"][index] = True
            if np.linalg.det(basis) < 0:
                basis[:, -1] *= -1
            degenerate = np.abs(np.diff(new)) <= params.tolerance * new[:-1]
            basis[:, np.r_[False, degenerate] | np.r_[degenerate, False]] = np.nan
            result["axes"][index] = basis
            return
        ratios, frame = new, basis


@PropertyBase.dataclass
class EllipsoidProfile(PropertyBase[dict[str, Any]]):
    """Fit independent, concentric ellipsoidal shells about the origin.

    Parameters
    ----------
    bins : Bin1D
        Untransformed radial grid on the same selection and frame.
    shell : {"major", "volume"}, keyword-only, default major
        Meaning of the supplied shell radii.
    min_particles : int, keyword-only, default 20
        Required positive-mass particles per shell, at least three.
    tolerance : float, keyword-only, default 0.001
        Relative tolerance on the specified numerical checks.
    max_iterations : int, keyword-only, default 100
        Maximum passes before reporting incomplete convergence.

    Returns
    -------
    dict
        ``.run(sim).value`` contains b_over_a, c_over_a, axes of shape (shell, 3, 3)
        and converged per shell.

    See Also
    --------
    PrincipalAxes : Diagonalize a single inertia tensor.

    Notes
    -----
    Use an untransformed Bin1D("r", ...) on the active view to set the
    radial intervals. Each shell starts spherical. At every iteration
    select positive-mass members using the current ellipsoid, then fit
    the mass-weighted second moments about the current origin. With
    "major" the bounds specify the long semiaxis. With "volume" they are
    the equal-volume sphere radii. Independently fitted shells can overlap.

    Results include r_min and r_max in kpc, final membership counts, number
    of iterations and convergence flags. A fit requires both fractional
    axis-ratio changes and the Frobenius change of the normalized shape
    matrix to be at most tolerance. Too few members, unresolved thickness
    or an exhausted iteration budget give NaN ratios and axes. Columns of
    axes are major, intermediate and minor directions. Directions within
    a repeated eigenspace (relative separation <= tolerance) are NaN.

    Examples
    --------
    For six equal gas masses at opposite ends of all Cartesian axes at 1 kpc, test
    spherical symmetry.

    >>> from pynbodyext.properties import EllipsoidProfile
    >>> from pynbodyext.calculate import Bin1D
    >>> import numpy as np
    >>> bins = Bin1D("r", edges=[0, 2])
    >>> out = EllipsoidProfile(bins, min_particles=6)(gas)
    >>> assert out["converged"][0] and np.isclose(out["c_over_a"][0], 1)
    """

    signature_name = "pynbodyext.properties.EllipsoidProfile"

    bins: Param[BinNDResult]
    shell: Literal["major", "volume"] = Param.static(default="major", kw_only=True)
    min_particles: int = Param.static(default=20, kw_only=True)
    tolerance: float = Param.static(default=1e-3, kw_only=True)
    max_iterations: int = Param.static(default=100, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to EllipsoidProfile or its Pipeline instead of bins.")
        if self.shell not in ("major", "volume"):
            raise ValueError("shell must be major or volume.")
        as_integer(self.min_particles, "min_particles", 3)
        as_integer(self.max_iterations, "max_iterations")
        if not isinstance(self.tolerance, (int, float, np.floating)) or not 0 < self.tolerance < 1:
            raise ValueError("tolerance must be a positive number below one.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Fit ellipsoidal shells independently from the supplied spherical radial bins."""
        bins = params.bins
        _radial_groups(sim, particle_inputs(bins))
        if bins.axes[0].prop != "r" or np.any(bins.mins < 0) or not np.isfinite(bins.maxs).all():
            raise ValueError("bins must define finite nonnegative spherical radii.")
        xyz = _vectors(sim, "pos", "kpc")
        mass = gas_scalar(sim, "mass", "Msol", readonly=True)
        context = sim.conversion_context()
        # A supplied radial field can use a different length unit from pos.
        scale = sim["pos"].units.ratio(bins.mins.units, **context)
        positive = mass > 0
        if not positive.all():
            xyz, mass = xyz[positive], mass[positive]
            if scale != 1:
                xyz *= scale
        elif scale != 1:
            # The full float64 array can be a borrowed (possibly strided) view.
            xyz = xyz * scale
        size = bins.nbins
        result = {
            "profile_definition": {"shell": params.shell, "include_rightmost": bins.axes[0].include_rightmost},
            "r_min": bins.mins.in_units("kpc", **context),
            "r_max": bins.maxs.in_units("kpc", **context),
            "count": np.zeros(size, dtype=int),
            "iterations": np.zeros(size, dtype=int),
            "converged": np.zeros(size, dtype=bool),
            "b_over_a": np.full(size, np.nan),
            "c_over_a": np.full(size, np.nan),
            "axes": np.full((size, 3, 3), np.nan),
        }
        for index in range(size):
            _fit_shell(xyz, mass, index, params, result)
        return result
