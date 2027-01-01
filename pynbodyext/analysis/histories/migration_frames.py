"""Normalize stellar measurements and sampled tracks before measuring controlled references."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.analysis.actions import orbital_actions
from pynbodyext.analysis.guiding import guiding_centre
from pynbodyext.analysis.histories.stellar_timeline import formation_dates
from pynbodyext.analysis.histories.trajectories import ParticleTrajectories, validate_tracks
from pynbodyext.analysis.orbital_frame import basis, symmetry
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.analysis.stellar import StellarComponents, StellarFeatures
from pynbodyext.analysis.stellar_features import formation_values
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.kernels.field_diagnostics import inside_sample
from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.kernels.orbit_units import SPEED, physical, vectors
from pynbodyext.util.arrays import integer_ids, scalar_in_units


def _birth_clock(
    dates: SimArray, name: str, original: Any, scale: float | None
) -> tuple[SimArray, str, float | None, np.ndarray]:
    """Restore declared birth precision after a particle sample promoted values to double."""
    kind = "time" if name == "formation" else "scale_factor"
    unit = "Gyr" if name == "formation" else "1"
    if original is not None:
        if not isinstance(original, str) or not original.strip() or (name == "aform" and original != "1"):
            raise ValueError("Supply the original float32 time unit or '1' for aform.")
        if kind == "time" and not units.has_unit(dates):
            raise ValueError("Formation times require units.")
        declared = float(units.Unit(original).ratio(dates.units))
        if scale is not None and not np.isclose(scale, declared, rtol=4e-15, atol=0):
            raise ValueError("The declared float32 unit conflicts with the recorded field scale.")
        scale = declared
    observed, factor = formation_values(dates, name, kind, len(dates), {}, single_scale=scale)
    formed = observed > 0
    return SimArray(observed[formed], unit), kind, factor, formed


def _track_sample(tracks: ParticleTrajectories, row: int, source: Mapping[str, Any], ids: np.ndarray) -> dict[str, Any]:
    """Read a sampled chart in physical coordinates and exclude unformed type members."""
    if not isinstance(source, Mapping) or not {"potential", "axis", "center", "bulk_velocity"} <= source.keys():
        raise ValueError("Each track frame requires potential, axis, center and bulk_velocity.")
    keep = tracks.present[row].copy()
    mass = tracks.fields["mass"]
    assert tracks.velocity is not None
    if not all(units.has_unit(c) for c in (tracks.position, tracks.velocity, mass)):
        raise ValueError("Sampled position, velocity and mass need physical units.")
    center = vectors(source["center"], "kpc", "center")
    bulk = vectors(source["bulk_velocity"], SPEED, "bulk_velocity")
    if center.shape != (3,) or bulk.shape != (3,):
        raise ValueError("Supply one centre and rest velocity per frame.")
    period = source.get("box_size")
    period = None if period is None else scalar_in_units(period, "kpc", "box_size")
    formation = None
    factor = None
    kind = "time"
    clocks = {"formation", "aform"} & tracks.fields.keys()
    if len(clocks) > 1:
        raise ValueError("Supply only one formation clock.")
    original = source.get("formation_single_unit")
    if clocks:
        name = next(iter(clocks))
        scale = tracks.single_scales[row].get(name) if tracks.single_scales else None
        formation, kind, factor, formed = _birth_clock(tracks.fields[name][row, keep], name, original, scale)
        keep[keep] = formed
    elif original is not None:
        raise ValueError("formation_single_unit requires a sampled formation or aform field.")
    pos = minimum_image(physical(tracks.position[row, keep], "kpc", "position") - center, period)
    vel = physical(tracks.velocity[row, keep], SPEED, "velocity") - bulk
    return {
        "ids": ids[keep],
        "id_field": tracks.id_field,
        "mass": mass[row, keep],
        "position": SimArray(pos, "kpc"),
        "velocity": SimArray(vel, SPEED),
        "formation": formation,
        "formation_kind": kind,
        "formation_single_scale": factor,
        "center": SimArray(center, "kpc"),
        "bulk_velocity": SimArray(bulk, SPEED),
        "box_size": period,
        "axis": source["axis"],
        "potential": source["potential"],
    }


def track_samples(
    tracks: ParticleTrajectories, frames: Mapping[int, Mapping[str, Any]] | None
) -> tuple[dict[int, dict[str, Any]], dict[int, str], dict[int, SavedResultRef | None]]:
    """Project observed rows of a detached trajectory, retaining its receipts and exact keys."""
    keys = validate_tracks(tracks, unique=True, require_mass=True)
    if tracks.velocity is None or not isinstance(frames, Mapping):
        raise ValueError("Use sampled velocities and supply track_frames.")
    signed = any(int(k) < 0 for k in keys)
    if not all((-(2**63) <= int(k) < 2**63 if signed else 0 <= int(k) < 2**64) for k in keys):
        raise ValueError("Track IDs must fit a single exact 64-bit integer type.")
    ids = keys.astype(np.int64 if signed else np.uint64)
    samples, gaps, refs = {}, {}, {}
    for i, s in enumerate(tracks.snapshots):
        refs[s] = tracks.refs[i]
        if tracks.reasons[i] is not None:
            gaps[s] = str(tracks.reasons[i])
        elif s not in frames:
            raise ValueError(f"Missing track_frames entry for snapshot {s}.")
        else:
            samples[s] = _track_sample(tracks, i, frames[s], ids)
    if not samples:
        raise ValueError("At least one measured epoch is required.")
    return samples, gaps, refs


def orientation(value: Any) -> np.ndarray:
    """Validate a proper rotation from input axes to the common inertial axes."""
    matrix = physical(value, "1", "orientation")
    if (
        matrix.shape != (3, 3)
        or not np.allclose(matrix.T @ matrix, np.eye(3), rtol=0, atol=1e-9)
        or np.linalg.det(matrix) < 0
    ):
        raise ValueError("Each orientation must be a proper orthogonal 3 by 3 rotation.")
    return matrix.copy()


def prepare(
    sample: Any, snap: int, time: float, scale: float | None, rotation: np.ndarray, tracked: bool
) -> Measurement:
    """Require physical stellar target columns and preserve the provenance of the input frame."""
    if isinstance(sample, StellarComponents):
        sample = sample.features
    if not tracked and not isinstance(sample, StellarFeatures):
        raise ValueError("Use StellarFeatures or StellarComponents at every measured epoch.")
    ids = integer_ids(sample["ids"], "stellar IDs", unique=True).copy()
    if ids.dtype.kind not in "iu" or not isinstance(sample["id_field"], str) or not sample["id_field"].strip():
        raise ValueError("Supply a named stellar ID field with integer array storage.")
    if not all(units.has_unit(sample[k]) for k in ("position", "velocity", "mass", "center", "bulk_velocity")):
        raise ValueError("Positions, velocities, masses and the rest frame require physical units.")
    mass = physical(sample["mass"], "Msol", "mass")
    p, v = vectors(sample["position"], "kpc", "position"), vectors(sample["velocity"], SPEED, "velocity")
    if (
        mass.shape != (len(ids),)
        or p.shape != (len(ids), 3)
        or p.shape != v.shape
        or (mass < 0).any()
        or not np.isfinite(mass.sum())
    ):
        raise ValueError("Require one position, velocity and nonnegative mass per stellar ID.")
    center = vectors(sample["center"], "kpc", "center")
    bulk = vectors(sample["bulk_velocity"], SPEED, "bulk_velocity")
    if center.shape != (3,) or bulk.shape != (3,):
        raise ValueError("Require one physical center and rest velocity per epoch.")
    formation_dates(sample, time, scale)
    model = sample["potential"]
    if not isinstance(model, PotentialModel):
        raise ValueError("Supply the measured potential at every epoch.")
    axis = np.asarray(sample["axis"])
    if axis.shape != (3,) or np.ma.is_masked(sample["axis"]):
        raise ValueError("Require a directed pole or an explicitly missing stellar axis.")
    pole = np.full(3, np.nan) if np.isnan(axis).all() else basis(axis)[2]
    return Measurement(
        ids=ids,
        id_field=sample["id_field"],
        mass=SimArray(mass.copy(), "Msol"),
        formation=deepcopy(sample["formation"]),
        formation_kind=sample["formation_kind"],
        formation_single_scale=sample.get("formation_single_scale"),
        snapshot=snap,
        time_gyr=float(time),
        scale_factor=None if scale is None else float(scale),
        center=SimArray(center.copy(), "kpc"),
        bulk_velocity=SimArray(bulk.copy(), SPEED),
        box_size=sample.get("box_size"),
        aperture=sample.get("aperture"),
        axis=rotation @ pole,
        local_axis=pole,
        orientation=rotation,
        model=model,
        p=p,
        v=v,
        warnings=tuple(sample.get("warnings", ())),
    )


@dataclass(frozen=True)
class ReferenceField:
    """A symmetric field with the rotation from its original chart to aligned axes."""

    model: PotentialModel
    rotation: np.ndarray
    source_quality: dict[str, Any] | None = None

    @property
    def aligned(self) -> PotentialModel:
        """Do not transfer a native height cut to an aligned copy with a new z."""
        if "quality" in self.model and not np.array_equal(self.rotation[2], [0.0, 0.0, 1.0]):
            return PotentialModel(components=self.model.components, gravity=self.model.gravity)
        return self.model


def aligned_model(model: PotentialModel, pole: np.ndarray, average: bool, rotation: np.ndarray) -> ReferenceField:
    """Prepare a frozen model and retain the chart of any validation sample."""
    if average:
        source = model.quality_summary().get("potential_quality")
        return ReferenceField(model.axisymmetric(pole), rotation, source)
    if symmetry(model, pole) not in ("axisymmetric", "spherical"):
        raise ValueError("Migration requires a symmetric field or explicitly chosen symmetrize=True.")
    return ReferenceField(deepcopy(model), rotation)


def _measure(
    view: ReferenceField, p: np.ndarray, v: np.ndarray, grid: np.ndarray, min_lz: float, options: Mapping[str, Any]
) -> Measurement:
    quality: dict[str, Any] = {}
    axis = None
    if "quality" in view.model:
        # Return to the fitted chart even for spherical fields. The validation
        # sample can be a thin disc with a preferred direction in this chart.
        p, v, axis = p @ view.rotation, v @ view.rotation, view.rotation[2]
    guide = guiding_centre(view.model, p, v, axis=axis, radii=grid, min_lz=min_lz)
    actions = orbital_actions(view.model, p, v, axis=axis, **options)
    if "potential_quality" in guide:
        quality.update(
            potential_quality=guide["potential_quality"],
            in_sample_bounds=guide["in_sample_bounds"],
            guiding_in_sample_bounds=guide["guiding_in_sample_bounds"],
            turning_in_sample_bounds=actions["turning_in_sample_bounds"],
        )
    elif view.source_quality is not None:
        quality.update(
            source_potential_quality=dict(view.source_quality),
            source_in_sample_bounds=inside_sample(p @ view.rotation, view.source_quality["sample_bounds_kpc"]),
        )
    if quality:
        quality["source_to_aligned"] = view.rotation.copy()
    return Measurement(
        **quality,
        radius=guide.radius,
        guiding_radius=guide.guiding_radius,
        offset=guide.offset,
        lz=guide.lz,
        jr=actions.jr.copy(),
        jz=actions.jz.copy(),
        guiding_reason=guide.reason,
        guiding_reasons=guide["reasons"],
        action_reason=actions.reason,
        action_reasons=actions["reasons"],
        method=actions["method"],
        approximate=actions["approximate"],
        low_momentum=actions["low_momentum"],
        near_transition=actions.near_transition,
        near_resonance=actions.near_resonance,
        separation_error=actions.separation_error,
        focal_length=actions["focal_length"],
        action_error=actions.action_error[:, [0, 2]],
        converged=actions.converged,
        barrier=actions.barrier,
    )


def measure_frame(
    frame: Measurement,
    reference: ReferenceField,
    common: np.ndarray,
    grid: np.ndarray,
    average: bool,
    min_lz: float,
    options: Mapping[str, Any],
    anchor: bool,
) -> Measurement:
    """Recenter at every epoch and change one reference choice at a time."""
    p, v, model = frame.pop("p"), frame.pop("v"), frame.pop("model")
    transform = common @ frame["orientation"]
    fixed = _measure(reference, p @ transform.T, v @ transform.T, grid, min_lz, options)
    frame["fixed"] = fixed
    if not np.isfinite(frame["axis"]).all():
        frame.update(tilted=None, epoch=None, potential=None)
        return frame
    local = basis(frame["local_axis"])
    q, u = p @ local.T, v @ local.T
    shared = np.allclose(frame["axis"], common[2], rtol=0, atol=1e-13)
    if shared:
        frame["tilted"] = deepcopy(fixed)
    else:
        # Fix the in-plane directions in the common chart so that relabelling
        # one input cannot change where the tilted orbit samples a fitted field.
        tilt = basis(frame["axis"]) @ frame["orientation"]
        frame["tilted"] = _measure(reference, p @ tilt.T, v @ tilt.T, grid, min_lz, options)
    if anchor:
        frame.update(epoch=deepcopy(frame["tilted"]), potential=deepcopy(reference.aligned))
    else:
        current = aligned_model(model, frame["local_axis"], average, local)
        frame.update(epoch=_measure(current, q, u, grid, min_lz, options), potential=current.aligned)
    return frame
