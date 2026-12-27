"""Fixed-reference comparisons of measured filament networks across snapshots."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.histories.trajectories import _timeline_values
from pynbodyext.calculate.study.table import StudyTable
from pynbodyext.kernels.filament_matching import _match_settings, match_filaments
from pynbodyext.kernels.filaments import _branch
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import lengths_in_kpc

__all__ = ["filament_history"]


def _rejection(result: Mapping[str, Any], branch: int, policy: str) -> str | None:
    match = result["match"][branch]
    if match < 0:
        return "unmatched"
    if policy == "unique":
        pairs = result["pairs"]
        other = np.sum(pairs["eligible"] & (pairs["target"] == match))
        if result["candidate_count"][branch] != 1 or other != 1:
            return "ambiguous"
    if policy != "best" and not result["mutual"][branch]:
        return "nonreciprocal"
    return None


def filament_history(
    source: StudyTable | Mapping[int, dict[str, Any] | None],
    label: str | None = None,
    *,
    reference: int,
    tolerance: Any,
    branch: int = 0,
    spacing: Any = None,
    min_coverage: float = 0.5,
    min_alignment: float = 0.5,
    landmark_tolerance: Any = None,
    policy: str = "unique",
) -> dict[str, Any]:
    """Find counterparts of one reference branch in a detached sequence of spatial graphs.

    Parameters
    ----------
    source : StudyTable or mapping
        Timeline of graph results or nonnegative snapshot numbers mapped to
        graphs in one physical frame. Use None for explicitly missing outputs.
    label : str, optional
        The skeleton column of a study. Omit for a snapshot mapping.
    reference : int
        Available snapshot anchoring every comparison.
    tolerance : length
        Maximum segment distance in kpc for local correspondence.
    branch : int, default 0
        Zero-based reference branch.
    spacing : length, optional
        Maximum arc spacing in kpc, default half the tolerance.
    min_coverage : float, default 0.5
        Fraction required in each direction.
    min_alignment : float, default 0.5
        Minimum mean absolute tangent cosine.
    landmark_tolerance : length, optional
        Require two labelled terminal maxima and a single interior
        saddle at each epoch within this distance of the reference landmarks.
    policy : {"unique", "mutual", "best"}
        Require a single eligible counterpart on both sides, reciprocal
        first choices or only a reference-side first choice, respectively.

    Returns
    -------
    dict
        Increasing snapshots, original receipts and gap reasons, local
        branch indices (-1 for unavailable), orientation, branch lengths,
        distances and offsets in kpc, bidirectional coverage and candidate
        counts. Rejected matches have no measured length or offset.

    See Also
    --------
    match_filaments : Inspect all candidate pairs between two epochs.
    filament_frame : Orient accepted counterparts with the reversed flag.

    Notes
    -----
    Each epoch is compared to the anchor in isolation. This avoids drift
    across gaps but may lose a moving feature. A geometric association
    cannot establish material identity, a merger or a boundary velocity.
    Open, periodic, projected and differently registered frames require
    a common geometry before matching.

    Examples
    --------
    >>> from pynbodyext.properties import filament_graph, filament_history
    >>> a = filament_graph([[0, 0], [2, 0]], [[0, 1]])
    >>> b = filament_graph([[2, 1], [0, 1]], [[0, 1]])
    >>> h = filament_history({4: a, 5: None, 6: b}, reference=4, tolerance=1.5)
    >>> assert h["branch"].tolist() == [0, -1, 0] and h["reversed"][-1]
    """
    if policy not in ("unique", "mutual", "best"):
        raise ValueError("Choose unique, mutual or best for policy.")
    anchor = as_integer(reference, "reference", 0)
    branch = as_integer(branch, "branch", 0)
    _match_settings(tolerance, spacing, min_coverage, min_alignment, landmark_tolerance)
    graphs, reasons, refs = _timeline_values(source, label, allow_empty=True)
    if anchor not in graphs:
        raise ValueError("Choose an available reference snapshot.")
    for snap, g in graphs.items():
        if not isinstance(g, Mapping) or not {"vertices", "links", "branch_ptr", "length"} <= g.keys():
            raise ValueError(f"Expected a filament graph at snapshot {snap}.")
    ref = graphs[anchor]
    _branch(ref, branch)
    snaps = tuple(sorted(graphs.keys() | reasons.keys()))
    n = len(snaps)
    accepted = np.full(n, -1, dtype=np.intp)
    distance = np.full(n, np.nan)
    length = np.full(n, np.nan)
    offset = np.full((n, len(ref["axes"])), np.nan)
    coverage = np.full((n, 2), np.nan)
    reversed_ = np.zeros(n, dtype=bool)
    count = np.zeros(n, dtype=np.intp)
    reciprocal = np.zeros(n, dtype=bool)
    for i, snap in enumerate(snaps):
        if snap not in graphs:
            continue
        graph = graphs[snap]
        if snap == anchor:
            accepted[i] = branch
            length[i] = lengths_in_kpc(ref["length"])[branch]
            distance[i] = 0
            offset[i] = 0
            coverage[i] = 1
            reciprocal[i] = True
            count[i] = 1
            continue
        result = match_filaments(
            ref,
            graph,
            tolerance,
            spacing=spacing,
            min_coverage=min_coverage,
            min_alignment=min_alignment,
            landmark_tolerance=landmark_tolerance,
        )
        j = result["match"][branch]
        count[i] = result["candidate_count"][branch]
        reciprocal[i] = result["mutual"][branch]
        if reason := _rejection(result, branch, policy):
            reasons[snap] = reason
        else:
            accepted[i] = j
            length[i] = lengths_in_kpc(graph["length"])[j]
            distance[i] = result["distance"][branch]
            offset[i] = result["offset"][branch]
            coverage[i] = result["coverage"][branch]
            reversed_[i] = result["reversed"][branch]
    return {
        "snapshots": snaps,
        "reasons": tuple(reasons.get(i) for i in snaps),
        "refs": tuple(refs.get(i) for i in snaps),
        "branch": accepted,
        "length": SimArray(length, "kpc"),
        "distance": SimArray(distance, "kpc"),
        "offset": SimArray(offset, "kpc"),
        "coverage": coverage,
        "reversed": reversed_,
        "mutual": reciprocal,
        "candidate_count": count,
        "reference": anchor,
        "policy": policy,
    }
