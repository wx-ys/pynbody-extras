"""Exact-ID stellar component budgets within one epoch and across a branch study."""

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.histories import _stellar_alignment as alignment
from pynbodyext.analysis.histories.timeline import coordinates, snapshot_axis, timeline_values
from pynbodyext.analysis.stellar import StellarComponents
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.util._integers import is_integer
from pynbodyext.util.arrays import match_ids, scalar_in_units

__all__ = ["ComponentTransition", "ComponentHistory", "compare_components", "component_history"]


class ComponentTransition(Measurement):
    """Mass budget and identity evidence for two measured stellar decompositions.

    Attributes
    ----------
    names, count, mass_before, mass_after : tuple, ndarray and SimArray
        Shared-ID tables (origin, destination) including unclassified.
        The two Msol tables use different endpoint masses for the same pairs.
    shared_ids, source_labels, target_labels, frozen_labels : ndarray
        Exact IDs and indices into names. A frozen label of -1 means
        no applicable earlier classifier decision on the later features.
    state, states : ndarray and tuple
        Evidence category per shared ID and the corresponding names.
    restart_agreement : ndarray or None
        Smaller fraction of starts in agreement with the best fit at the
        two endpoints, per shared ID. NaN for an ineligible row and None
        unless both results compared multiple starts.
    count_by_state, mass_before_by_state, mass_after_by_state : ndarray and SimArray
        Tables (state, origin, destination) in counts and Msol. Sum the first
        axis to recover the shared-ID totals.
    axis_cosine, max_axis_tilt : float
        Directed angle cosine between the two normals and the tilt limit in degrees.
    missing_ids, entered_ids, birth_ids : ndarray
        Observed only at the first endpoint, only at the second without
        recent formation evidence, or only at the second with dated birth.
    missing_mass, entered_mass, birth_mass, change : SimArray
        Vectors by component in Msol. Missing IDs need not be destroyed.
    cluster_overlap, cluster_match, cluster_ambiguous : SimArray and ndarray
        Shared mass matrix in Msol by statistical cluster, maximum-overlap
        partner (-1 for none) and absence of a strict two-sided majority.

    See Also
    --------
    compare_components : Compare classifiers within one epoch.
    component_history : Budget changes along a measured branch.

    Notes
    -----
    A candidate changes label under the old classifier as well as the
    refitted one. This can still reflect orbital phase, a different frame,
    normalization or gravitational field. Confirmed rows require supplied
    independent evidence. Mirrored quotas lack a fixed decision function.

    Examples
    --------
    Given a measured interval step,

    >>> assert len(step.ids_for("candidate")) <= len(step.shared_ids)
    """

    if TYPE_CHECKING:
        names: tuple[str, ...]
        shared_ids: np.ndarray
        source_labels: np.ndarray
        target_labels: np.ndarray
        frozen_labels: np.ndarray
        missing_ids: np.ndarray
        birth_ids: np.ndarray
        entered_ids: np.ndarray
        birth_dates_available: bool
        same_epoch: bool
        warnings: tuple[str, ...]
        axis_cosine: float
        max_axis_tilt: float
        cluster_overlap: SimArray
        cluster_match: np.ndarray
        cluster_ambiguous: np.ndarray
        state: np.ndarray
        restart_agreement: np.ndarray | None
        states: tuple[str, ...]
        count: np.ndarray
        mass_before: SimArray
        mass_after: SimArray
        count_by_state: np.ndarray
        mass_before_by_state: SimArray
        mass_after_by_state: SimArray
        change: SimArray
        entered_mass: SimArray
        birth_mass: SimArray
        missing_mass: SimArray

    def ids_for(self, state: str, *, min_agreement: float | None = None) -> np.ndarray:
        """Return shared IDs in one evidence category, in later sample order.

        Optionally require at least min_agreement in (0, 1] at each
        endpoint. Both mixture fits must have compared multiple starts.
        This screen leaves the full evidence and mass tables unchanged.
        """
        if state not in self.states:
            raise ValueError(f"Expected one of {self.states}.")
        keep = self.state == self.states.index(state)
        if min_agreement is not None:
            cut = scalar_in_units(min_agreement, None, "min_agreement")
            if not 0 < cut <= 1:
                raise ValueError("min_agreement must be in (0, 1].")
            if self.restart_agreement is None:
                raise ValueError("Agreement requires multiple mixture starts at both endpoints.")
            keep &= self.restart_agreement >= cut
        return self.shared_ids[keep]


class ComponentHistory(Measurement):
    """Detached stellar mass and membership changes along a measured timeline.

    Attributes
    ----------
    snapshots, times : tuple and SimArray
        Output numbers in increasing order and cosmic ages in Gyr.
    id_field, scale_factors, epoch_info : str, ndarray or None and tuple
        Shared ID field, optional expansion factors and per-epoch settings,
        reference axes, energy scales and warnings. Missing epochs have no settings.
    names, mass, expected_mass : tuple and SimArray
        Named columns, hard and probability-weighted mass in Msol by epoch.
        Unmeasured epochs contain NaNs. The last column is unclassified.
    intervals : tuple
        One ComponentTransition per adjacent pair, or None at a gap.
    reasons, refs : tuple
        Missing or cadence reasons and pinned Study references by epoch.

    See Also
    --------
    component_history : Assemble a history from observations.
    ComponentTransition : Inspect the shared and unmatched stars.

    Notes
    -----
    A cadence break belongs to the later endpoint. A measured sample
    there can start the next interval. Mass evolution includes stellar
    mass loss and sample changes.

    Examples
    --------
    Given a history named history,

    >>> assert history.mass.shape == (len(history.snapshots), len(history.names))
    """

    if TYPE_CHECKING:
        snapshots: tuple[int, ...]
        epoch_info: tuple[dict[str, Any] | None, ...]
        scale_factors: np.ndarray | None
        id_field: str
        times: SimArray
        names: tuple[str, ...]
        mass: SimArray
        expected_mass: SimArray
        intervals: tuple[ComponentTransition | None, ...]
        reasons: tuple[str | None, ...]

    @property
    def refs(self) -> tuple[SavedResultRef | None, ...]:
        """Restore typed receipts from portable detached data, retaining explicit gaps."""
        return tuple(SavedResultRef.from_dict(r) if r is not None else None for r in self["receipts"])


def _names(results: list[StellarComponents]) -> tuple[str, ...]:
    if len({r.features.id_field for r in results}) != 1:
        raise ValueError("Use a common stellar ID field across measurements.")
    return (*dict.fromkeys(name for r in results for name in r.names), "unclassified")


def _summary(result: StellarComponents) -> dict[str, Any]:
    """Keep compact interpretation metadata without duplicating particle catalogues."""
    info = {k: result[k] for k in ("method", "names", "seed", "weighting", "settings", "min_probability", "warnings")}
    for key in (
        "axis",
        "energy_scale",
        "spin",
        "center",
        "bulk_velocity",
        "aperture",
        "formation_kind",
        "formation_field",
    ):
        info[key] = result.features.get(key)
    info.update(n_components=result.model.get("n_components"), energy_cut=result.model.get("energy_cut"))
    info.update(winner=result.search.get("winner"), restart_disagreement=result.search.get("restart_disagreement"))
    return deepcopy(info)


def _evidence(confirmed: Mapping[tuple[int, int], Any] | None) -> dict[tuple[int, int], Any]:
    if confirmed is None:
        return {}
    if not isinstance(confirmed, Mapping) or any(
        not isinstance(key, tuple) or len(key) != 2 or not all(is_integer(s, 0) for s in key) for key in confirmed
    ):
        raise ValueError("Supply confirmed_transfers as a mapping by integer snapshot pairs.")
    return dict(confirmed)


def _boundary(result: StellarComponents, value: float) -> float:
    """Compare clocks at the precision and in the unit used to store stellar births."""
    factor = result.features.get("formation_single_scale")
    if factor is not None:
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid formation coordinate scale.")
        return float(np.float32(value / factor)) * factor
    dates = result.features.formation
    if dates is not None and dates.dtype == np.float32:
        return float(np.float32(value))
    return value


def _formation(result: StellarComponents, time: float, scale: float | None) -> np.ndarray | None:
    f = result.features
    if f.formation is None:
        return None
    if f.formation_kind not in ("time", "scale_factor") or not hasattr(f.formation, "in_units"):
        raise ValueError("Supply a formation time or scale factor with units.")
    physical = f.formation_kind == "time"
    upper = time if physical else scale
    if upper is None:
        raise ValueError("Supply scale_factors for formation scale coordinates.")
    values = np.asarray(f.formation.in_units("Gyr" if physical else "1"))
    upper = _boundary(result, upper)
    if (
        values.shape != (len(f.ids),)
        or np.ma.is_masked(f.formation)
        or not np.isfinite(values).all()
        or (values <= 0).any()
        or (values > upper).any()
    ):
        raise ValueError("Invalid formation coordinates or birth after the observed epoch.")
    return values


def _check_shared_births(left: StellarComponents, right: StellarComponents, i: np.ndarray, j: np.ndarray) -> None:
    a, b = left.features, right.features
    if a.formation is None or b.formation is None or a.formation_kind != b.formation_kind:
        return
    unit = "Gyr" if a.formation_kind == "time" else "1"
    first, last = np.asarray(a.formation.in_units(unit))[i], np.asarray(b.formation.in_units(unit))[j]
    rounded = any(
        f.get("formation_single_scale") is not None or (f.formation is not None and f.formation.dtype == np.float32)
        for f in (a, b)
    )
    if not np.allclose(first, last, rtol=2e-7 if rounded else 1e-12, atol=0.0):
        raise ValueError("Inconsistent formation coordinates for a shared ID. Check the ID namespace.")


def _compare(
    left: StellarComponents,
    right: StellarComponents,
    names: tuple[str, ...],
    *,
    same_epoch: bool,
    born: np.ndarray | None = None,
    confirmed: Any = None,
    max_axis_tilt: float = 30.0,
) -> ComponentTransition:
    i, j = match_ids(left.ids, right.ids)
    a, b = (alignment.mapped_labels(r, names) for r in (left, right))
    m, w = (np.asarray(r.features.mass.in_units("Msol"), dtype=float) for r in (left, right))
    size = len(names)

    def budget(labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return np.bincount(labels, weights, minlength=size).astype(float)

    missing = np.ones(len(a), dtype=bool)
    missing[i] = False
    entered = np.ones(len(b), dtype=bool)
    entered[j] = False
    if born is not None and born[j].any():
        raise ValueError("A shared ID cannot have formed after its earlier observation.")
    _check_shared_births(left, right, i, j)
    newborn = entered & born if born is not None else np.zeros(len(b), dtype=bool)
    entered &= ~newborn
    evidence = alignment.distinguish(
        left, right, i, j, a[i], b[j], names, same_epoch=same_epoch, confirmed=confirmed, max_axis_tilt=max_axis_tilt
    )
    overlap, match, ambiguous = alignment.clusters(left, right, i, j, np.minimum(m[i], w[j]))
    key = (size * evidence["state"].astype(np.intp) + a[i]) * size + b[j]

    def pairs(weight: np.ndarray | None) -> np.ndarray:
        return np.bincount(key, weight, minlength=len(alignment.STATES) * size**2).reshape(-1, size, size)

    counts = pairs(None)
    before, after = pairs(m[i]).astype(float, copy=False), pairs(w[j]).astype(float, copy=False)
    return ComponentTransition(
        **evidence,
        names=names,
        same_epoch=same_epoch,
        source_labels=a[i],
        target_labels=b[j],
        count_by_state=counts,
        mass_before_by_state=SimArray(before, "Msol"),
        mass_after_by_state=SimArray(after, "Msol"),
        count=counts.sum(axis=0),
        mass_before=SimArray(before.sum(axis=0), "Msol"),
        mass_after=SimArray(after.sum(axis=0), "Msol"),
        missing_ids=left.ids[missing],
        entered_ids=right.ids[entered],
        birth_ids=right.ids[newborn],
        birth_dates_available=born is not None,
        missing_mass=SimArray(budget(a[missing], m[missing]), "Msol"),
        entered_mass=SimArray(budget(b[entered], w[entered]), "Msol"),
        birth_mass=SimArray(budget(b[newborn], w[newborn]), "Msol"),
        change=SimArray(budget(b, w) - budget(a, m), "Msol"),
        cluster_overlap=SimArray(overlap, "Msol"),
        cluster_match=match,
        cluster_ambiguous=ambiguous,
    )


def compare_components(first: StellarComponents, second: StellarComponents) -> ComponentTransition:
    """Compare two classifications of one epoch using exact stellar IDs.

    Parameters
    ----------
    first, second : StellarComponents
        Measured samples of the same snapshot and ID namespace. Selections,
        methods and label orders may differ.

    Returns
    -------
    ComponentTransition
        Counts and endpoint masses by name, ID alignment, unmatched
        populations and an overlap-based statistical cluster assignment.

    See Also
    --------
    component_history : Compare selected stellar samples across cosmic time.

    Notes
    -----
    All changes among classified shared stars are reclassifications.
    Different methods can give different physical meanings to the same
    name. For chronologically distinct snapshots use component_history.

    Examples
    --------
    Given one measured StellarFeatures object f,

    >>> from pynbodyext.properties import compare_components
    >>> check = compare_components(f.decompose("abadi"), f.decompose("jehistogram"))
    >>> assert check.count.sum() == len(f.ids)
    """
    alignment.validate(first)
    alignment.validate(second)
    return _compare(first, second, _names([first, second]), same_epoch=True)


def component_history(
    source: StudyTable | Mapping[int, StellarComponents | None],
    label: str | None = None,
    *,
    times_gyr: Mapping[int, float],
    scale_factors: Mapping[int, float] | None = None,
    max_snapshot_gap: int | None = None,
    max_axis_tilt: Any = 30.0,
    confirmed_transfers: Mapping[tuple[int, int], Any] | None = None,
) -> ComponentHistory:
    """Track stellar component masses and classify evidence for changes of membership.

    Parameters
    ----------
    source : mapping or StudyTable
        Map nonnegative snapshot numbers to StellarComponents or explicit
        gaps (None), or supply a measured branch study with this column.
    label : str, optional
        Column name for a branch StudyTable only.
    times_gyr : mapping
        Increasing nonnegative cosmic ages in Gyr by measured snapshot.
    scale_factors : mapping, optional
        Increasing positive values required for formation scale factors.
    max_snapshot_gap : int, optional
        Break intervals spanning more than this many output numbers.
    max_axis_tilt : angle, default 30
        Maximum permitted change of directed axis in degrees, between
        zero and 90. Orthogonal or reversed normals are always incompatible.
    confirmed_transfers : mapping, optional
        Independently verified changed stellar IDs keyed by adjacent
        (earlier, later) snapshot pairs. Never deduced from labels alone.

    Returns
    -------
    ComponentHistory
        Detached hard and soft mass tables, interval budgets, gaps and receipts.

    See Also
    --------
    compare_components : Compare two analyses of the same epoch.

    Notes
    -----
    The common ID field must refer to one namespace throughout. A birth
    requires absence at the earlier endpoint and a supplied formation
    coordinate in (earlier, later]. Without it, report an entering ID.
    Each shared particle contributes its measured mass at each endpoint.
    For mixtures, signed cuts and pole cones also apply the earlier decisions to the
    later normalized features. A change under fixed decisions is a candidate,
    subject to changes of the field and of the reference frame. With
    more than max_axis_tilt degrees of tilt, changes remain ambiguous.

    Examples
    --------
    Given two decompositions early and late,

    >>> from pynbodyext.properties import component_history
    >>> h = component_history({8: early, 9: late}, times_gyr={8: 5.0, 9: 5.2})
    >>> assert h.intervals[0].count.sum() == len(h.intervals[0].shared_ids)
    """
    tilt = scalar_in_units(max_axis_tilt, "deg", "max_axis_tilt")
    if not 0 <= tilt <= 90:
        raise ValueError("max_axis_tilt must be between 0 and 90 degrees.")
    frames, gaps, refs = timeline_values(source, label)
    snapshots = tuple(sorted(frames.keys() | gaps.keys()))
    axis = snapshot_axis(
        snapshots,
        tuple(gaps.get(s) for s in snapshots),
        tuple(refs.get(s) for s in snapshots),
        times_gyr,
        max_snapshot_gap,
    )
    scales = None
    if scale_factors is not None:
        if not isinstance(scale_factors, Mapping):
            raise ValueError("scale_factors must be a mapping.")
        scales = coordinates(snapshots, tuple(gaps.get(s) for s in snapshots), scale_factors, "1", "scale_factors")
        if (scales <= 0).any() or (np.diff(scales[np.isfinite(scales)]) <= 0).any():
            raise ValueError("scale_factors must be positive and strictly increasing.")
    measured: dict[int, StellarComponents] = {}
    for s in snapshots:
        if s in frames:
            frame = frames[s]
            alignment.validate(frame)
            assert isinstance(frame, StellarComponents)
            measured[s] = frame
    names = _names(list(measured.values()))
    mass = np.full((len(snapshots), len(names)), np.nan)
    expected = np.full_like(mass, np.nan)
    intervals: list[ComponentTransition | None] = [None] * (len(snapshots) - 1)
    confirmed = _evidence(confirmed_transfers)
    for idx, snap in enumerate(snapshots):
        if snap not in measured:
            continue
        result = measured[snap]
        for table, soft in ((mass, False), (expected, True)):
            values = result.masses(soft=soft)
            table[idx] = [float(values.get(name, 0.0)) for name in names]
        dates = _formation(result, axis.times[idx], scales[idx] if scales is not None else None)
        if not idx or axis.reasons[idx] is not None or snapshots[idx - 1] not in measured:
            continue
        earlier = snapshots[idx - 1]
        born = None
        if dates is not None:
            lower = axis.times[idx - 1]
            if result.features.formation_kind == "scale_factor":
                assert scales is not None and result.features.formation is not None
                lower = scales[idx - 1]
            born = dates > _boundary(result, lower)
        intervals[idx - 1] = _compare(
            measured[earlier],
            result,
            names,
            same_epoch=False,
            max_axis_tilt=tilt,
            born=born,
            confirmed=confirmed.pop((earlier, snap), None),
        )
    if confirmed:
        raise ValueError("Confirmed transfer keys must refer to observed adjacent intervals without gaps.")
    return ComponentHistory(
        snapshots=snapshots,
        id_field=next(iter(measured.values())).features.id_field,
        scale_factors=scales,
        epoch_info=tuple(_summary(measured[s]) if s in measured else None for s in snapshots),
        times=SimArray(axis.times, "Gyr"),
        names=names,
        mass=SimArray(mass, "Msol"),
        expected_mass=SimArray(expected, "Msol"),
        intervals=tuple(intervals),
        reasons=axis.reasons,
        receipts=tuple(ref.as_dict() if ref is not None else None for ref in axis.refs),
    )
