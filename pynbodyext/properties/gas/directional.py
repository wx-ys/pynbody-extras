"""Direction-resolved CGM profiles and angular votes for candidate boundaries."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, CalcRuntime, Param, PropertyBase
from pynbodyext.calculate.bins._measurements._radial import _ratio
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.properties._axes import freeze_axis
from pynbodyext.properties._gas import gas_scalar, resolve_shell_params
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

from .star_formation import _check_names

__all__ = ["DirectionalCGM"]


def _angular_grid(directions: Any, solid_angles: Any) -> tuple[np.ndarray, np.ndarray]:
    if np.ma.is_masked(directions) or np.ma.is_masked(solid_angles):
        raise ValueError("Angular grid entries cannot be masked.")
    if units.has_unit(directions):
        directions = directions.in_units("1")
    if units.has_unit(solid_angles):
        solid_angles = solid_angles.in_units("sr")
    axes = np.asarray(directions)
    omega = np.asarray(solid_angles)
    if axes.ndim != 2 or axes.shape[1] != 3 or not len(axes) or axes.dtype.kind not in "iuf":
        raise ValueError("directions must contain unit three-vectors.")
    axes = axes.astype(float)
    length = np.linalg.norm(axes, axis=1)
    if not np.allclose(length, 1, rtol=1e-7, atol=0):
        raise ValueError("Provide unit directions.")
    if len(np.unique(axes / length[:, None], axis=0)) != len(axes):
        raise ValueError("Use distinct directions.")
    if omega.shape != (len(axes),) or omega.dtype.kind not in "iuf" or not np.all(np.isfinite(omega) & (omega > 0)):
        raise ValueError("Supply a positive solid angle for each direction.")
    return axes, omega.astype(float)


def _nearest(xyz: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Bound temporary dot-product storage and prefer the first direction at ties."""
    nearest = np.empty(len(xyz), dtype=np.intp)
    block = max(1, 1_000_000 // len(axes))
    for start in range(0, len(xyz), block):
        part = slice(start, start + block)
        nearest[part] = np.argmax(xyz[part] @ axes.T, axis=1)
    return nearest


def _cell_groups(xyz: np.ndarray, axis: BinAxis, axes: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Assign a common particle selection to angular cells and half-open shells."""
    if not np.isfinite(xyz).all():
        raise ValueError("Positions must be finite.")
    radius = np.hypot.reduce(xyz, axis=1) * scale
    shells, inside = axis.assign(radius)
    inside &= radius > 0
    cell = _nearest(xyz[inside], axes)
    return inside, shells[inside] * len(axes) + cell


def _candidates(mean: np.ndarray, edges: np.ndarray, weights: np.ndarray, params: Any) -> dict[str, Any]:
    inner, outer = mean[:-1], mean[1:]
    valid = np.isfinite(inner) & np.isfinite(outer)
    if params.threshold is None:
        # Compare min/max to avoid overflow at high contrast. A zero
        # denominator in a multiplicative change has no defined jump.
        small, large = np.minimum(inner, outer), np.maximum(inner, outer)
        ratio = _ratio(small, large)
        eligible = valid & (small > 0) & (ratio <= 1 / _scalar(params.min_jump, "1", "min_jump"))
        score = np.where(eligible, ratio, np.inf)
    else:
        cut = _scalar(params.threshold, params.field_units, "threshold")
        eligible = valid & ((inner >= cut) != (outer >= cut))
        score = np.where(eligible, 0.0, np.inf)
    hit = np.any(eligible, axis=0)
    indices = np.argmin(score[:, hit], axis=0) if np.any(hit) else np.empty(0, dtype=np.intp)
    candidates = np.full(len(weights), np.nan)
    candidates[hit] = edges[indices + 1]
    votes = np.bincount(indices, weights=weights[hit], minlength=len(inner)).astype(float)
    return {
        "candidate_radius": SimArray(candidates, "kpc"),
        "candidate_fraction": float(weights[hit].sum()),
        "vote_fraction": votes,
        "pair_coverage": valid @ weights,
    }


@PropertyBase.dataclass
class DirectionalCGM(PropertyBase[dict[str, Any]]):
    """Measure mass-weighted gas fields in spherical shells and angular cells.

    Parameters
    ----------
    radial_edges : sequence or calculator
        Increasing nonnegative shell edges in position units or labelled lengths.
    directions : array-like
        Unit directions with shape (cells, 3).
    solid_angles : array-like
        Positive solid angle per direction in steradians.
    field : str, keyword-only, default temp
        Nonnegative scalar gas field.
    field_units : unit-like, keyword-only, default K
        Target unit of the measured field.
    threshold : float, keyword-only, optional
        Optional crossing level in field units.
    min_jump : float, keyword-only, default 2.0
        Minimum ratio between adjacent positive means.

    Returns
    -------
    dict
        ``.run(sim).value`` contains count, mass and mean per shell and direction,
        dimensionless coverage per shell and candidate_radius in kpc per direction.

    See Also
    --------
    DirectionalShocks : Check thermodynamic jump candidates.

    Notes
    -----
    Centre, unwrap and select gas upstream. Bare radial_edges use position
    units. Half-open shells exclude the final edge. The origin has no
    direction and is omitted. Particles go to the nearest supplied unit
    three-vector by angle, with ties resolved in input order. solid_angles
    are positive quadrature weights in sr. They affect coverage and votes,
    never a cell's mass. Provide weights appropriate for the angular grid.

    count, mass (Msol) and mean have shape (shell, direction). Use a
    nonnegative field in field_units. Zero mass gives NaN. coverage and
    pair_coverage give the fractions of supplied solid angle with a defined
    mean in each shell and in each adjacent pair respectively.

    Each direction votes once for the common edge of the adjacent positive
    means with the greatest multiplicative contrast at least min_jump.
    With threshold, vote instead for the first adjacent crossing in either
    direction (equality is on the high side). Ties favour smaller radii.
    Gaps are never bridged. candidate_radius is NaN for no vote. vote_fraction
    at each internal edge and candidate_fraction over all edges both use
    the full supplied solid angle. These are candidate boundaries only.
    Shock identification requires separate physical diagnostics.

    Examples
    --------
    Use a centred gas sample at 1 kpc with positive mass and temperature of 10000 K.

    >>> from pynbodyext.properties import DirectionalCGM
    >>> import numpy as np
    >>> model = DirectionalCGM([0, 2], [[1, 0, 0], [-1, 0, 0]], [2 * np.pi, 2 * np.pi])
    >>> out = model(gas)
    >>> assert np.allclose(out["mean"], 1e4)
    """

    signature_name = "pynbodyext.properties.DirectionalCGM"

    radial_edges: Param[Any] = Param(field_name="pos")
    directions: Any = Param.static()
    solid_angles: Any = Param.static()
    field: str = Param.static(default="temp", kw_only=True)
    field_units: str = Param.static(default="K", kw_only=True)
    threshold: Any = Param.static(default=None, kw_only=True)
    min_jump: float = Param.static(default=2.0, kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges")
        _check_names(self.field, self.field_units)
        if _scalar(self.min_jump, "1", "min_jump") <= 1:
            raise ValueError("min_jump must exceed one.")
        axes, omega = _angular_grid(self.directions, self.solid_angles)
        # Preserve the grid itself in the recipe, including for large arrays.
        self.directions = tuple(tuple(map(float, row)) for row in axes)
        self.solid_angles = tuple(map(float, omega))
        record_init_value(self, "directions", self.directions)
        record_init_value(self, "solid_angles", self.solid_angles)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve radial boundaries for the angular cells in the snapshot's position units."""
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure gas mass and field means by shell and direction and identify candidate transition radii."""
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring directional profiles.")
        edges = _boundaries(params.radial_edges, "radial_edges")
        if len(edges) < 2 or edges[0] < 0:
            raise ValueError("Supply at least two nonnegative radial_edges.")
        axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
        axes = np.asarray(params.directions)
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        omega = np.asarray(params.solid_angles)
        weights = omega / omega.sum()
        pos = sim["pos"]
        xyz = np.asarray(pos, dtype=float)
        inside, group = _cell_groups(xyz, axis, axes)
        shape = (axis.nbins, len(axes))
        size = axis.nbins * len(axes)
        mass = gas_scalar(sim, "mass", "Msol")[inside]
        values = gas_scalar(sim, params.field, params.field_units)[inside]
        amounts = np.bincount(group, weights=mass, minlength=size).reshape(shape).astype(float, copy=False)
        weighted = np.bincount(group, weights=values * mass, minlength=size).reshape(shape).astype(float, copy=False)
        mean = _ratio(weighted, amounts)
        physical = edges * pos.units.ratio("kpc", **sim.conversion_context())
        return {
            "directions": axes,
            "profile_axes": {"count": 0, "mass": 0, "mean": 0, "coverage": 0},
            "profile_definition": {
                "field": params.field,
                "directions": params.directions,
                "solid_angles": params.solid_angles,
            },
            "solid_angles": SimArray(omega, "sr"),
            "radial_edges": SimArray(physical, "kpc"),
            "field": params.field,
            "count": np.bincount(group, minlength=size).reshape(shape),
            "mass": SimArray(amounts, "Msol"),
            "mean": SimArray(mean, params.field_units),
            "coverage": (amounts > 0) @ weights,
            **_candidates(mean, physical, weights, params),
        }
