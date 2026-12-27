"""Oriented disk and side quadrature for spatial filament transport."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - inherited source annotation
from pynbodyext.extensions.postprocessors._filament_fields import (
    _check_keys,
    _inputs,
    _join_blocks,
    _Section,
    _section_blocks,
    _settings,
)
from pynbodyext.extensions.postprocessors._surface_transport import (
    _RATE,
    _RHO,
    _SPEED,
    _advective_fluxes,
    _budget,
    _center,
)
from pynbodyext.kernels._filament_sections import _components, _folded
from pynbodyext.kernels.filaments import _Graph, _length, filament_frame
from pynbodyext.util._integers import as_integer

__all__ = ["FilamentTransport", "filament_transport"]


def _station_budgets(area: np.ndarray, flux: SimArray, direction: np.ndarray) -> dict[str, Any]:
    """Reduce signed contributions separately for every disk or lateral strip."""
    values = np.asarray(flux).reshape(*area.shape, *flux.shape[1:])
    terms = _budget(area, values, flux.units, direction)
    return {k: terms[k] for k in ("net", "inflow", "outflow", "valid_area", "coverage")}


def _mean(area: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    good = np.isfinite(values)
    total = np.sum(np.where(good, area, 0.0), axis=1)
    weighted = np.sum(np.where(good, values, 0.0) * area, axis=1)
    return np.divide(weighted, total, out=np.full(len(area), np.nan), where=total > 0), total / area.sum(axis=1)


def _integrate(
    frame: _Graph,
    positions: np.ndarray,
    radial: np.ndarray,
    radii: np.ndarray,
    owned: np.ndarray,
    area: np.ndarray,
    normals: np.ndarray,
    samples: dict[str, np.ndarray],
    center: np.ndarray,
    keep_samples: bool,
) -> dict[str, Any]:
    n = len(area)
    area = area.reshape(n, -1)
    positions = positions.reshape(n, -1, 3)
    normals = np.broadcast_to(normals, positions.shape)
    # Construct the arm before adding the station's absolute coordinates.
    # A small aperture can otherwise lose most of its precision twice.
    lever = (radii[None, :, None, None] * radial[:, None]).reshape(positions.shape)
    arm = (np.asarray(frame["position"]) - center)[:, None, :] + lever
    radial = np.broadcast_to(radial[:, None], (n, len(radii), *radial.shape[1:])).reshape(positions.shape)
    owned = owned.reshape(n, -1)
    tangent = frame["tangent"][:, None, :]
    v = np.where(owned[:, :, None], samples["velocity"].reshape(n, -1, 3), np.nan)
    rho = np.where(owned, samples["density"].reshape(n, -1), np.nan)
    moving = samples.get("surface_velocity")
    # Analytic area elements enter the same crossing and advection law as mesh faces.
    vn, _, fluxes = _advective_fluxes(
        arm.reshape(-1, 3),
        normals.reshape(-1, 3),
        area.ravel(),
        v.reshape(-1, 3),
        rho.ravel(),
        None if moving is None else moving.reshape(-1, 3),
    )
    direction = vn.reshape(area.shape)
    mass_rate = np.asarray(fluxes["mass"])[:, None]
    fluxes["momentum"] = SimArray(mass_rate * v.reshape(-1, 3), _RATE + " " + _SPEED)
    # Project about the local axis without subtracting large, nearly equal
    # angular momentum budgets at a remote fixed origin.
    spin = np.sum(np.cross(lever, v) * tangent, axis=2)
    fluxes["spin"] = SimArray(mass_rate[:, 0] * spin.ravel(), _RATE + " kpc " + _SPEED)
    out: dict[str, Any] = {
        "area": SimArray(area.sum(axis=1), "kpc^2"),
        "owned_area": SimArray(np.where(owned, area, 0).sum(axis=1), "kpc^2"),
        **{key: _station_budgets(area, x, direction) for key, x in fluxes.items()},
    }
    components = _components(v, tangent, radial)
    components["crossing"] = direction
    for name, x in components.items():
        mean, support = _mean(area, x)
        out[name + "_velocity"] = SimArray(mean, _SPEED)
        out[name + "_coverage"] = support
    if "magnetic_field" in samples:
        b = np.where(owned[:, :, None], samples["magnetic_field"].reshape(n, -1, 3), np.nan)
        magnitude = np.hypot.reduce(b, axis=-1)
        cos = np.divide(np.sum(b * tangent, axis=-1), magnitude, out=np.full(area.shape, np.nan), where=magnitude > 0)
        out["magnetic_alignment"], out["magnetic_coverage"] = _mean(area, np.clip(np.abs(cos), 0, 1))
    if keep_samples:
        out["samples"] = {
            "position": SimArray(positions, "kpc"),
            "normal": normals,
            "area": SimArray(area, "kpc^2"),
            "owned": owned,
            "velocity": SimArray(v, _SPEED),
            "surface_velocity": SimArray(np.zeros_like(v) if moving is None else moving.reshape(v.shape), _SPEED),
            "density": SimArray(rho, _RHO),
            "radial": radial,
            **{k: x.reshape(n, -1, *x.shape[1:]) for k, x in fluxes.items()},
        }
    return out


def _block_rates(block: _Section, radii: np.ndarray, origin: np.ndarray, keep_samples: bool) -> dict[str, Any]:
    """Measure disks and lateral strips using an already transported global frame."""
    frame, pos, radial, owner, samples = block
    n, rings, angles, _ = pos.shape
    bins = rings - 1
    radius = radii[-1]
    arrays = {name: np.asarray(field) for name, field in samples.items()}
    disk_area = np.full((n, bins * angles), np.pi * radius**2 / (bins * angles))
    folded = _folded(frame, radius)
    jacobian = 1.0 - radius * np.sum(np.asarray(frame["curvature_vector"])[:, None, :] * radial, axis=-1)
    side_area = (
        (2 * np.pi * radius / angles) * np.asarray(frame["ds"])[:, None] * np.where(folded[:, None], 1.0, jacobian)
    )
    disk = _integrate(
        frame,
        pos[:, :-1],
        radial,
        radii[:-1],
        owner[:, :-1],
        disk_area,
        frame["tangent"][:, None, :],
        {k: x[:, :-1] for k, x in arrays.items()},
        origin,
        keep_samples,
    )
    side = _integrate(
        frame,
        pos[:, -1],
        radial,
        radii[-1:],
        owner[:, -1] & ~folded[:, None],
        side_area,
        radial,
        {k: x[:, -1] for k, x in arrays.items()},
        origin,
        keep_samples,
    )
    return {"folded": folded, "disk": disk, "side": side}


def filament_transport(
    skeleton: Mapping[str, Any],
    velocity: Any,
    density: Any,
    radius: Any,
    *,
    branch: int = 0,
    surface_velocity: Any = None,
    magnetic_field: Any = None,
    center: Any = (0.0, 0.0, 0.0),
    field_keys: Mapping[str, str] | None = None,
    spacing: Any = None,
    smoothing: Any = 0,
    reverse: bool = False,
    radial_bins: int = 8,
    azimuths: int = 32,
    overlap: str = "independent",
    keep_samples: bool = False,
) -> dict[str, Any]:
    """Integrate axial and lateral transport on moving sections of a three-dimensional filament.

    Parameters
    ----------
    skeleton : mapping
        Spatial xyz graph with a chosen branch. Projected and PPV graphs are invalid.
    velocity : grid or quantity
        Physical xyz flow vector with units.
    density : grid or quantity
        Nonnegative volume mass density with units.
    radius : length
        Positive disk and cylinder radius in kpc.
    branch : int, default 0
        Zero-based branch index.
    surface_velocity : grid or quantity, optional
        Prescribed boundary velocity, constant xyz, one vector per ordered
        station or a vector grid. Default stationary.
    magnetic_field : grid or quantity, optional
        Physical xyz field convertible to Gaussian units, used for alignment.
    center : array-like, default (0, 0, 0)
        Fixed angular momentum origin in unwrapped physical kpc.
    field_keys : mapping, optional
        Grid keys by input name. Defaults are density for density and values otherwise.
    spacing : length, optional
        Maximum station spacing in kpc, default branch vertices.
    smoothing : length, default 0
        Gaussian path smoothing sigma in kpc.
    reverse : bool, default False
        Reverse traversal and positive axial normals.
    radial_bins : int, default 8
        Number of equal-area disk annuli.
    azimuths : int, default 32
        Number of angular quadrature points, at least four.
    overlap : {"independent", "nearest"}
        Retain full sections or restrict each sample to its nearest branch.
    keep_samples : bool, default False
        Include per-sample areas, coordinates, normals, velocities and rates.

    Returns
    -------
    dict
        Frame, radius, origin, folded flags and station arrays in disk and
        side. Each has full and owned area in kpc², velocity components in
        km/s and signed mass, momentum, angular momentum, spin and kinetic
        budgets with independent coverage. Optional magnetic_alignment is
        area-mean absolute tangent cosine, undefined for zero fields.

    See Also
    --------
    surface_transport : Underlying oriented, moving surface budgets.
    filament_profile : Measure transverse structure and width.

    Notes
    -----
    Disk area is pi R². A strip uses R (1 - R curvature_vector dot
    radial) ds dtheta, positive outward. Omit folded strips when R kappa
    reaches one within the estimated coordinate roundoff and a square-root
    machine precision margin.
    Integrate density times (v - surface_velocity) dot
    normal. Transported momentum uses v, and spin uses its moment about
    the station tangent. Inflow is negative. Disk rates at successive
    stations must not be summed. Partial budgets include supported area
    only. No boundary motion, pressure or stress torque is inferred.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import filament_graph, filament_transport
    >>> g = filament_graph([[0, 0, 0], [0, 0, 2]], [[0, 1]])
    >>> v = SimArray([0.0, 0.0, 2.0], "kpc Gyr^-1")
    >>> r = filament_transport(g, v, SimArray(3.0, "Msol kpc^-3"), 1)
    >>> np.testing.assert_allclose(r["disk"]["mass"]["net"].in_units("Msol Gyr^-1"), 6 * np.pi)
    """
    if tuple(skeleton["axes"]) != ("x", "y", "z"):
        raise ValueError("Transport requires three physical spatial axes. PPV and projected maps are invalid.")
    if not isinstance(keep_samples, bool):
        raise ValueError("keep_samples must be boolean.")
    radius = _length(radius, "radius")
    origin = _center(center)
    bins = as_integer(radial_bins, "radial_bins")
    frame = filament_frame(skeleton, branch, spacing=spacing, smoothing=smoothing, reverse=reverse)
    radii = radius * np.r_[np.sqrt((np.arange(bins) + 0.5) / bins), 1.0]
    sources = {
        "velocity": velocity,
        "density": density,
        "surface_velocity": surface_velocity,
        "magnetic_field": magnetic_field,
    }
    keys = _check_keys(field_keys, sources)
    if velocity is None or density is None:
        raise ValueError("Supply both velocity and density.")
    sections = _section_blocks(skeleton, frame, radii, azimuths, overlap, sources, keys, transport=True)
    blocks = [_block_rates(section, radii, origin, keep_samples) for section in sections]
    return {
        "frame": frame,
        "radius": SimArray(radius, "kpc"),
        "center": SimArray(origin.copy(), "kpc"),
        "moving": surface_velocity is not None,
        "overlap": overlap,
        **_join_blocks(blocks),
    }


@PostprocessorBase.dataclass
class FilamentTransport(PostprocessorBase[dict[str, Any]]):
    """Measure mass, momentum and spin crossing oriented filament disks and lateral strips.

    Parameters
    ----------
    radius : length
        Physical radius in kpc.
    branch : int, default 0
        Zero-based branch to follow.
    center : array-like, default (0, 0, 0)
        Angular momentum origin in physical kpc.
    field_keys : mapping, optional
        Grid keys by input name. Defaults are density and values.
    spacing : length, optional
        Maximum station spacing in kpc, default measured vertices.
    smoothing : length, default 0
        Gaussian path smoothing sigma in kpc.
    reverse : bool, default False
        Reverse the branch orientation.
    radial_bins : int, default 8
        Equal-area annuli per disk.
    azimuths : int, default 32
        Angular nodes per ring, at least four.
    overlap : {"independent", "nearest"}
        Integrate independent surfaces or keep samples of the nearest branch.
    keep_samples : bool, default False
        Save individual quadrature nodes and contributions.
    input_names : sequence of str, optional
        Names for a combined source in operand order. The default is
        skeleton, density, velocity. Use distinct names.
    source : calculator
        Combine operands with & or supply a named Pipeline.
        Inputs named skeleton, velocity, density and optionally
        surface_velocity and magnetic_field in one spatial frame.

    Returns
    -------
    dict
        Per-station disk and side budgets with area, coverage, component
        velocities and optional magnetic alignment. Positive side flow is outward.

    See Also
    --------
    filament_transport : Integrate on measured fields.

    Notes
    -----
    A moving boundary changes the crossing velocity only. Angular momentum
    uses the chosen origin. Spin is measured about the local tangent.
    A disk is an independent section, while side strips carry arc weights.
    Three spatial axes are required.

    Examples
    --------
    Use a measured branch plan graph, mass density mass and a vector
    deposit velocity on a 3-D grid.

    >>> from pynbodyext.calculate import Pipeline
    >>> from pynbodyext.properties import FilamentTransport
    >>> src = Pipeline({"skeleton": graph, "density": mass, "velocity": velocity})
    >>> q = FilamentTransport("1 kpc", source=src)(sim)
    >>> assert (q["disk"]["mass"]["coverage"] <= 1).all()
    """

    signature_name = "pynbodyext.properties.FilamentTransport"
    radius: Any
    branch: int = 0
    center: Any = (0.0, 0.0, 0.0)
    field_keys: Mapping[str, str] | None = None
    input_names: Sequence[str] | None = None
    spacing: Any = None
    smoothing: Any = 0
    reverse: bool = False
    radial_bins: int = 8
    azimuths: int = 32
    overlap: str = "independent"
    keep_samples: bool = False

    def __post_init__(self) -> None:
        _settings(self)
        self.center = tuple(map(float, _center(self.center)))
        self.radius = _length(self.radius, "radius")
        self.radial_bins = as_integer(self.radial_bins, "radial_bins")
        for key in ("center", "radius", "radial_bins"):
            record_init_value(self, key, getattr(self, key))

    def process(self, value: Any) -> dict[str, Any]:
        """Integrate on the resolved skeleton and the named physical fields."""
        return filament_transport(
            **_inputs(value, self.input_names, transport=True),
            radius=self.radius,
            branch=self.branch,
            center=self.center,
            field_keys=self.field_keys,
            spacing=self.spacing,
            smoothing=self.smoothing,
            reverse=self.reverse,
            radial_bins=self.radial_bins,
            azimuths=self.azimuths,
            overlap=self.overlap,
            keep_samples=self.keep_samples,
        )
