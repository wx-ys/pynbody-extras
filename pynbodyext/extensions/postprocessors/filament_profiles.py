"""Longitudinal and transverse measurements on spatial filament branches."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - inherited source annotation
from pynbodyext.extensions.postprocessors._filament_fields import (
    _check_keys,
    _cut_context,
    _field_context,
    _inputs,
    _join_blocks,
    _Section,
    _section_blocks,
    _settings,
    _snapshot_cuts,
)
from pynbodyext.kernels._filament_sections import _branch_density, _components, _density_profile, _folded
from pynbodyext.kernels.filaments import _length, filament_frame
from pynbodyext.util.arrays import increasing_edges, lengths_in_kpc, scalar_in_units

__all__ = ["FilamentProfile", "filament_profile"]


def _radii(radii: Any) -> np.ndarray:
    x = increasing_edges(lengths_in_kpc(radii), "radii")
    if len(x) < 2 or x[0] != 0:
        raise ValueError("Supply increasing radii starting at zero and at least one positive radius.")
    return x


def _window(value: Any, radii: np.ndarray) -> float | None:
    if value is None:
        return None
    window = _length(value, "floor_window")
    if window > radii[-1]:
        raise ValueError("floor_window cannot exceed the outer radius.")
    return window


def _profile_fields(
    fields: Mapping[str, Any] | None, density: Any, velocity: Any, field_keys: Mapping[str, str] | None
) -> tuple[dict[str, Any], Mapping[str, str]]:
    custom = {} if fields is None else dict(fields)
    reserved = {"density", "velocity", "axial_velocity", "radial_velocity", "azimuthal_velocity", "skeleton"}
    if any(not isinstance(k, str) or not k.strip() or k in reserved for k in custom):
        raise ValueError("Use nonempty, distinct field names outside the reserved velocity and density keys.")
    if any(x is None for x in custom.values()):
        raise ValueError("Supply data for each named field.")
    if density is None and velocity is None and not custom:
        raise ValueError("Supply at least one field to measure.")
    keys = _check_keys(field_keys, {**custom, "density": density, "velocity": velocity})
    return custom, keys


def _block_profile(block: _Section, keep_samples: bool) -> dict[str, Any]:
    """Average supported angular samples separately for each station and radius."""
    frame, pos, radial, owner, sampled = block
    profile: dict[str, Any] = {}
    coverage: dict[str, Any] = {}
    samples: dict[str, Any] = {}
    out: dict[str, Any] = {"owned_fraction": owner.mean(axis=2), "profile": profile, "coverage": coverage}
    if keep_samples:
        out.update(samples=samples, positions=SimArray(pos, "kpc"), radial=radial, owned=owner)

    def add(name: str, data: SimArray) -> None:
        raw = np.asarray(data)
        valid = np.isfinite(raw) & owner.reshape(owner.shape + (1,) * (raw.ndim - 3))
        values = np.where(valid, raw, 0.0)
        n = valid.sum(axis=2)
        mean = np.divide(values.sum(axis=2), n, out=np.full(n.shape, np.nan), where=n > 0)
        profile[name] = SimArray(mean, data.units)
        coverage[name] = n / owner.shape[2]
        if keep_samples:
            samples[name] = SimArray(np.where(valid, raw, np.nan), data.units)

    for name, data in sampled.items():
        if name != "velocity":
            add(name, data)
            continue
        components = _components(np.asarray(data), frame["tangent"][:, None, None, :], radial[:, None, :, :])
        for component, values in components.items():
            if component != "axial":
                values[:, 0] = np.nan
            add(component + "_velocity", SimArray(values, data.units))
    return out


def filament_profile(
    skeleton: Mapping[str, Any],
    radii: Any,
    *,
    branch: int = 0,
    density: Any = None,
    velocity: Any = None,
    fields: Mapping[str, Any] | None = None,
    field_keys: Mapping[str, str] | None = None,
    background: Any = 0,
    floor_window: Any = None,
    spacing: Any = None,
    smoothing: Any = 0,
    reverse: bool = False,
    azimuths: int = 32,
    overlap: str = "independent",
    keep_samples: bool = False,
    cut_context: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Measure transverse fields, longitudinal samples, half-contrast width and line mass.

    Parameters
    ----------
    skeleton : mapping
        Spatial filament graph with two or three coordinate axes.
    radii : array-like
        Strictly increasing sample radii in kpc, beginning at zero.
    branch : int, default 0
        Zero-based path index.
    density : grid, image or quantity, optional
        Surface density in 2-D or volume density in 3-D, with physical units.
    velocity : grid or quantity, optional
        Cartesian velocity with units, resolved into local km/s components.
    cut_context : mapping, optional
        Conversion factors a and h for the background. Must agree with the density.
    fields : mapping, optional
        Additional named scalar or multicomponent grids or scalar constants.
    field_keys : mapping, optional
        Grid keys by input name, default density for density and values otherwise.
    background : scalar, default 0
        Density floor used for the half-contrast level only. Bare numbers
        use Msol per square or cubic kpc according to dimension.
    floor_window : length, optional
        Sliding radial interval in kpc for the minimum mean branch
        density and first radius reaching twice that floor.
    spacing : length, optional
        Maximum station separation in kpc, default original vertices.
    smoothing : length, default 0
        Gaussian smoothing sigma along the branch in kpc.
    reverse : bool, default False
        Reverse the ordered frame.
    azimuths : int, default 32
        Number of angular samples in 3-D, at least four. A map uses two sides.
    overlap : {"independent", "nearest"}
        Keep every sample or retain only those nearest to this branch.
    keep_samples : bool, default False
        Include individual values and positions before angular averaging.

    Returns
    -------
    dict
        Frame, radii, per-field profile and fractional coverage (station,
        radius, ...), axis values (station, ...), ownership and curvature
        warnings. Density adds width in kpc and enclosed and final line
        mass in Msol/kpc. Branch density averages unfolded samples by
        arc length, with coverage. A floor window adds floor_density,
        floor_interval and floor_radius. This radius requires complete
        support and central density above twice the floor.

    See Also
    --------
    FilamentProfile : Reuse upstream measurements.
    filament_transport : Integrate actual oriented crossing rates.

    Notes
    -----
    Interpolate in physical coordinates and average finite, owned samples
    equally around each ring or across both map sides. Integrate the
    piecewise linear mean against 2 pi r dr in space or 2 dr in projection.
    Line mass includes the background and requires complete coverage.
    Width is twice the first downward crossing of half the contrast above
    background, requiring continuous coverage through the crossing.
    A transverse velocity basis is undefined at zero radius. The folded
    flag marks radius times curvature at least one, allowing a margin of
    the square root of machine precision below the singular limit.

    Examples
    --------
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import filament_graph, filament_profile
    >>> g = filament_graph([[0, 0], [3, 0]], [[0, 1]])
    >>> p = filament_profile(g, [0, 1], density=SimArray(2.0, "Msol kpc^-2"))
    >>> assert float(p["line_mass"][0]) == 4
    """
    r = _radii(radii)
    window = _window(floor_window, r)
    if not isinstance(keep_samples, bool):
        raise ValueError("keep_samples must be boolean.")
    custom, keys = _profile_fields(fields, density, velocity, field_keys)
    frame = filament_frame(skeleton, branch, spacing=spacing, smoothing=smoothing, reverse=reverse)
    dim = len(skeleton["axes"])
    unit = f"Msol kpc^-{dim}"
    if density is not None:
        context = _cut_context(_field_context(density, keys.get("density", "density")), cut_context)
        bg = scalar_in_units(background, unit, "background", **context)
        if bg < 0:
            raise ValueError("background must be nonnegative.")
    elif cut_context or window is not None or scalar_in_units(background, None, "background") != 0:
        raise ValueError("background, cut_context and floor_window require density.")
    sources = {"density": density, "velocity": velocity, **custom}
    sections = _section_blocks(skeleton, frame, r, azimuths, overlap, sources, keys)
    out = _join_blocks([_block_profile(section, keep_samples) for section in sections])
    out.update(
        frame=frame,
        radii=SimArray(r.copy(), "kpc"),
        overlap=overlap,
        folded=_folded(np.asarray(frame["curvature"])[:, None], r),
    )
    profile, coverage = out["profile"], out["coverage"]
    if density is not None:
        out["background"] = SimArray(bg, unit)
        out.update(_density_profile(r, np.asarray(profile["density"]), coverage["density"], dim, bg))
        out.update(
            _branch_density(r, profile["density"], coverage["density"], np.asarray(frame["ds"]), out["folded"], window)
        )
    out["axis"] = {name: column[:, 0] for name, column in profile.items()}
    return out


@PostprocessorBase.dataclass
class FilamentProfile(PostprocessorBase[dict[str, Any]]):
    """Sample upstream fields along a branch and across its transverse directions.

    Parameters
    ----------
    radii : array-like
        Sample radii in kpc starting at zero, with at least one positive radius.
    branch : int, default 0
        Zero-based branch index.
    field_keys : mapping, optional
        Grid field keys by input name. Defaults are density and values.
    background : scalar, default 0
        Floor for width only, in physical density units.
    floor_window : length, optional
        Physical sliding window for a separate branch contrast radius.
    spacing : length, optional
        Maximum station spacing in kpc, default measured vertices.
    smoothing : length, default 0
        Gaussian smoothing sigma along the branch in kpc.
    reverse : bool, default False
        Reverse the path and its local frame.
    azimuths : int, default 32
        Angular samples in three dimensions, at least four.
    overlap : {"independent", "nearest"}
        Retain all samples or restrict to the nearest branch.
    keep_samples : bool, default False
        Retain individual angular samples.
    input_names : sequence of str, optional
        Names for a combined source in operand order. The default is
        skeleton, density and optionally velocity. Use distinct names.
    cut_context : mapping, optional
        Conversion factors a and h for the density background. Captured automatically
        from an attached scalar and checked against the density at replay.
    source : calculator
        Combine operands with & or supply a named Pipeline.
        Inputs named skeleton, optional density and velocity, and any additional named fields.

    Returns
    -------
    dict
        Frame, radial profiles, axis values, coverage and, for density,
        width and enclosed line mass at every station.

    See Also
    --------
    filament_profile : Measure a detached graph and fields.

    Notes
    -----
    Width uses the first downward half-contrast crossing. Line mass
    integrates the full density with continuous support from the centre.
    The two sides of a map are distinct from an azimuthal ring in space.

    Examples
    --------
    Use a deposited field mass and its measured skeleton graph with at least one branch.

    >>> from pynbodyext.calculate import Pipeline
    >>> from pynbodyext.properties import FilamentProfile
    >>> src = Pipeline({"skeleton": graph, "density": mass})
    >>> plan = FilamentProfile([0, 0.5, 1], source=src)
    >>> assert plan(sim)["profile"]["density"].shape[1] == 3
    """

    signature_name = "pynbodyext.properties.FilamentProfile"
    radii: Any
    branch: int = 0
    field_keys: Mapping[str, str] | None = None
    input_names: Sequence[str] | None = None
    background: Any = 0
    floor_window: Any = None
    spacing: Any = None
    smoothing: Any = 0
    reverse: bool = False
    azimuths: int = 32
    overlap: str = "independent"
    keep_samples: bool = False
    cut_context: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        _settings(self)
        self.radii = tuple(map(float, _radii(self.radii)))
        record_init_value(self, "radii", self.radii)
        self.floor_window = _window(self.floor_window, np.asarray(self.radii))
        record_init_value(self, "floor_window", self.floor_window)
        _snapshot_cuts(self, "background")

    def process(self, value: Any) -> dict[str, Any]:
        """Measure named fields from the same resolved source value."""
        fields = dict(_inputs(value, self.input_names))
        return filament_profile(
            fields.pop("skeleton"),
            self.radii,
            branch=self.branch,
            density=fields.pop("density", None),
            velocity=fields.pop("velocity", None),
            fields=fields,
            field_keys=self.field_keys,
            background=self.background,
            cut_context=self.cut_context,
            floor_window=self.floor_window,
            spacing=self.spacing,
            smoothing=self.smoothing,
            reverse=self.reverse,
            azimuths=self.azimuths,
            overlap=self.overlap,
            keep_samples=self.keep_samples,
        )
