"""Arc-length integration of static vector fields in physical coordinates."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from pynbody.sph.kernels import CubicSplineKernel
from scipy.spatial import cKDTree

from pynbodyext.calculate import PostprocessorBase, PropertyBase
from pynbodyext.properties._gas import gas_volume
from pynbodyext.properties._neighbourhood import coordinates, minimum_image
from pynbodyext.properties.fields import _read, sample_grid
from pynbodyext.util._particle_fields import gas_scalar
from pynbodyext.util.arrays import scalar_in_units as _scalar

from .grid_rays import _freeze, _point, _prepare

__all__ = ["Streamline", "streamline", "SPHStreamline"]


class _Sample(NamedTuple):
    values: np.ndarray
    coverage: float
    stop: str | None = None

    def tangent(self) -> np.ndarray:
        if self.stop:
            raise _Stop(self.stop)
        tangent = self.values[:3]
        scale = np.max(np.abs(tangent))
        if not scale:
            raise _Stop("stagnation")
        normalized = tangent / scale
        return normalized / np.linalg.norm(normalized)


class _Stop(Exception):
    """An intermediate RK stage reached an unsupported or stationary point."""


_Probe = Callable[[np.ndarray], _Sample]
_Row = tuple[float, np.ndarray, _Sample]


def _branch(probe: _Probe, initial: _Row, step: float, length: float, sign: int) -> tuple[list[_Row], str]:
    rows: list[_Row] = []
    _, point, sample = initial
    # An exact multiple rounded up by one ulp must not create a tiny last step.
    n = int(np.ceil(np.nextafter(length / step, 0.0)))
    arc = 0.0
    for i in range(max(n, 1)):
        target = length if i + 1 >= n else (i + 1) * step
        h = (target - arc) * sign
        try:
            a = sample.tangent()
            b = probe(point + h * a / 2).tangent()
            c = probe(point + h * b / 2).tangent()
            d = probe(point + h * c).tangent()
        except _Stop as stop:
            return rows, str(stop)
        candidate = point + h * (a + 2 * b + 2 * c + d) / 6
        if np.array_equal(candidate, point):
            return rows, "no_progress"
        sample = probe(candidate)
        if sample.stop:
            return rows, sample.stop
        point = candidate
        rows.append((sign * target, point, sample))
        arc = target
    return rows, "length"


def _integrate(
    probe: _Probe,
    seed: Any,
    step: Any,
    length: Any,
    direction: str,
    unit: Any,
    period: np.ndarray | None,
    origin: Any = 0.0,
) -> tuple[dict[str, Any], np.ndarray]:
    seed = _point(seed)
    step = _scalar(step, "kpc", "step")
    length = _scalar(length, "kpc", "length")
    if min(step, length) <= 0 or direction not in ("forward", "backward", "both"):
        raise ValueError("Supply positive step and length and choose forward, backward or both.")
    initial = (0.0, seed, probe(seed))
    rows = [initial]
    termination = {}
    for name, sign in (("backward", -1), ("forward", 1)):
        if direction in ("both", name):
            branch, termination[name] = _branch(probe, initial, step, length, sign)
            rows = branch[::-1] + rows if sign < 0 else rows + branch
    arc, xyz, samples = zip(*rows, strict=True)
    locations = np.asarray(xyz)
    values = np.stack([s.values for s in samples])
    crossings = np.zeros(locations.shape, dtype=np.int64)
    if period is not None:
        crossings = (np.floor((locations - origin) / period) - np.floor((seed - origin) / period)).astype(np.int64)
    return {
        "position": SimArray(locations, "kpc"),
        "arc_length": SimArray(arc, "kpc"),
        "vector": SimArray(values[:, :3], unit),
        "coverage": SimArray([s.coverage for s in samples], "1"),
        "termination": termination,
        "crossings": crossings,
    }, values[:, 3:]


def streamline(
    grid: Mapping[str, Any],
    seed: Any,
    step: Any,
    length: Any,
    *,
    field: str = "values",
    fields: Sequence[str] = (),
    direction: str = "both",
) -> dict[str, Any]:
    """Integrate the normalized vector field in a single frozen 3D grid.

    Parameters
    ----------
    grid : mapping
        Three-dimensional Cartesian vector data with xyz components last.
    seed : array-like
        Starting physical xyz position in kpc.
    step : length
        Positive arc step in kpc.
    length : length
        Maximum path length in kpc per direction.
    field : str, default "values"
        Vector field used to determine the local tangent.
    fields : sequence of str, optional
        Additional scalar quantities sampled along the line.
    direction : {"forward", "backward", "both"}
        Integrate along the field, against it or in both directions (default).

    Returns
    -------
    dict
        Positions and signed arc lengths in kpc, crossings, vector coverage,
        sampled fields and termination reasons for each branch.

    See Also
    --------
    SPHStreamline : Trace a gas field directly from particle kernels.

    Notes
    -----
    Use one grid or a Pipeline mapping field names to aligned deposit results.
    A named deposit supplies its same-named column if present, otherwise values.
    Supply xyz seed, step and length per direction in physical kpc. Fourth
    order Runge-Kutta uses trilinear sampling, shortening the last step to
    hit length. Only fully supported steps are appended. The seed remains
    even for immediate termination. Reasons are length, boundary, no_support,
    stagnation or no_progress. This line does not track motion in time.

    position is unwrapped in xyz. crossings counts signed periodic box
    offsets relative to the seed. arc_length increases from the negative
    branch to the positive branch. coverage marks supported vectors.
    Additional scalar fields are sampled independently at the stored positions
    and remain NaN where missing.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The velocity points along +x everywhere.

    >>> import numpy as np
    >>> from pynbodyext.properties import streamline
    >>> line = streamline(grid, [1, 1, 1], 0.1, 0.25, field="velocity")
    >>> np.testing.assert_allclose(line["position"][[0, -1], 0], [0.75, 1.25])
    """
    source = _prepare(grid, field, fields, vector=True)
    for name in fields:
        if name in ("temp", "rho") and np.any(np.asarray(source[name]) < 0):
            raise ValueError(f"{name} must be nonnegative.")
    order = ["xyz".index(a) for a in source["axes"]]
    low, high = np.array([(e[0], e[-1]) for e in source["edges"]]).T
    right = np.asarray(source["include_rightmost"])
    period = (high - low)[np.argsort(order)] if source["periodic"] else None

    def probe(point: np.ndarray) -> _Sample:
        q = point[order]
        if period is None and (np.any(q < low) or np.any(q > high) or np.any((q == high) & ~right)):
            return _Sample(np.full(3, np.nan), 0.0, "boundary")
        values = np.asarray(sample_grid(source, q, field))
        if not np.isfinite(values).all():
            return _Sample(values, 0.0, "no_support")
        return _Sample(values, 1.0)

    result, _ = _integrate(probe, seed, step, length, direction, source[field].units, period, low[np.argsort(order)])
    points = result["position"][:, order]
    result["fields"] = {name: sample_grid(source, points, name) for name in fields}
    return result


def _freeze_line(node: Any) -> None:
    if isinstance(node.fields, str):
        raise ValueError("Use a sequence of scalar field names.")
    _freeze(
        node,
        seed=_point(node.seed),
        step=_scalar(node.step, "kpc", "step"),
        length=_scalar(node.length, "kpc", "length"),
        fields=tuple(node.fields),
    )


@PostprocessorBase.dataclass
class Streamline(PostprocessorBase[dict[str, Any]]):
    """Apply streamline to a deposited vector field or aligned Pipeline.

    Parameters
    ----------
    seed : array-like
        Starting physical xyz position in kpc.
    step : length
        Positive arc step in kpc.
    length : length
        Maximum path length in kpc per direction.
    field : str, default "values"
        Grid vector key with physical xyz components last.
    fields : sequence of str, optional
        Additional scalar quantities sampled along the line.
    direction : {"forward", "backward", "both"}
        Integrate along the field, against it or in both directions (default).
    source : calculator
        Deposited vector grid or pipeline of aligned grids.

    Returns
    -------
    dict
        .run(sim).value contains positions and signed arc lengths in kpc, vector
        coverage, sampled fields and termination status for each branch.

    See Also
    --------
    streamline : Trace a line from a detached field.

    Notes
    -----
    Integrate along the unit vector in each requested direction with fourth-order
    Runge–Kutta steps. The line traces a static field, so arc length does not
    encode travel time. A zero vector or unsupported intermediate point ends the
    branch.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import Streamline, ParticleDeposit
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> trace = Streamline([1, 1, 1], 0.1, 0.25, source=speed)
    >>> np.testing.assert_allclose(trace(layer)["position"][[0, -1], 0], [0.75, 1.25])
    """

    signature_name = "pynbodyext.properties.Streamline"
    seed: Any
    step: Any
    length: Any
    field: str = "values"
    fields: Sequence[str] = ()
    direction: str = "both"

    def __post_init__(self) -> None:
        _freeze_line(self)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Trace a streamline from the seed through a gridded vector field in the requested direction."""
        return streamline(
            value, self.seed, self.step, self.length, field=self.field, fields=self.fields, direction=self.direction
        )


def _sph_probe(sim: SimSnap, combined: np.ndarray, smooth_field: str, box: float | None) -> _Probe:
    # The source index stays fixed while the integration points move.
    pos, scale = coordinates(sim, None)
    pos = pos * scale
    if box is not None:
        pos = (pos % box) % box
    tree = cKDTree(pos, boxsize=box)
    smooth = gas_scalar(sim, smooth_field, "kpc", positive=True)
    volumes = gas_volume(sim) / units.kpc.in_units("cm") ** 3
    radius = 2 * np.max(smooth, initial=0.0)
    kernel = CubicSplineKernel()
    missing = _Sample(np.full(combined.shape[1], np.nan), 0.0, "no_support")

    def probe(point: np.ndarray) -> _Sample:
        target = point if box is None else (point % box) % box
        idx = np.asarray(tree.query_ball_point(target, radius), dtype=np.intp)
        if not len(idx):
            return missing
        distance = np.linalg.norm(minimum_image(pos[idx] - target, box), axis=1)
        h = smooth[idx]
        weights = kernel.value(distance / h, 1.0) / h**3 * volumes[idx]
        total = weights.sum()
        if total <= 0:
            return missing
        return _Sample((weights @ combined[idx]) / total, float(total))

    return probe


@PropertyBase.dataclass
class SPHStreamline(PropertyBase[dict[str, Any]]):
    """Trace a static gas field with one reusable source index.

    Parameters
    ----------
    seed : array-like
        Starting physical xyz position in kpc.
    step : length
        Positive arc step in kpc.
    length : length
        Maximum path length in kpc per direction.
    field : str, default "vel"
        Particle vector determining the local tangent.
    fields : sequence of str, optional
        Additional scalar quantities sampled along the line.
    direction : {"forward", "backward", "both"}
        Integrate along the field, against it or in both directions (default).
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.
    box_size : length, optional
        Cubic period in kpc.

    Returns
    -------
    dict
        .run(sim).value contains positions and signed arc lengths in kpc, vector
        coverage, sampled fields and termination status for each branch.

    See Also
    --------
    SPHSample : Check interpolation and support at selected points.

    Notes
    -----
    Use physical xyz seed, step, length per direction, and optional cubic
    box_size (bare kpc). Field values follow normalized SPHSample volume
    weights. coverage is their dimensionless pre-normalization sum.
    Direction and outputs follow streamline.

    Use the kernel-interpolated unit tangent for arc-length steps. A branch can
    end before reaching the requested length if it runs out of kernel support.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc. Use h
    = 0.4 kpc, density 1 Msol/kpc³ and velocity -10 km/s along z at the first
    point.

    >>> import numpy as np
    >>> from pynbodyext.properties import SPHStreamline
    >>> trace = SPHStreamline([0.5] * 3, 0.1, 0.2, direction="forward")
    >>> np.testing.assert_allclose(trace(gas)["position"][-1], [0.5, 0.5, 0.3])
    """

    signature_name = "pynbodyext.properties.SPHStreamline"
    seed: Any
    step: Any
    length: Any
    field: str = "vel"
    fields: Sequence[str] = ()
    direction: str = "both"
    smooth_field: str = "smooth"
    box_size: Any = None

    def __post_init__(self) -> None:
        _freeze_line(self)
        if self.box_size is not None:
            _freeze(self, box_size=_scalar(self.box_size, "kpc", "box_size"))
            if self.box_size <= 0:
                raise ValueError("box_size must be positive.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Integrate a streamline through an SPH vector field and sample optional scalars along its path."""
        names = (params.field, *params.fields)
        if len(set(names)) != len(names):
            raise ValueError("Use distinct fields.")
        data = []
        physical = []
        for i, name in enumerate(names):
            values, unit = _read(sim, name, None)
            if values.shape != ((len(sim), 3) if not i else (len(sim),)):
                raise ValueError("Supply one vector and optional scalar fields.")
            if i and name in ("temp", "rho") and np.any(values < 0):
                raise ValueError(f"{name} must be nonnegative.")
            data.append(values)
            physical.append(unit)
        probe = _sph_probe(sim, np.column_stack(data), params.smooth_field, params.box_size)
        period = None if params.box_size is None else np.full(3, params.box_size)
        result, extras = _integrate(
            probe, params.seed, params.step, params.length, params.direction, physical[0], period
        )
        result["fields"] = {name: SimArray(extras[:, i], physical[i + 1]) for i, name in enumerate(params.fields)}
        return result
