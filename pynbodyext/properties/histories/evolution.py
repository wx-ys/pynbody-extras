"""Changes in angular momentum along an observed main branch."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from pynbody import units

from pynbodyext.calculate.bins._measurements._spin import spin_angle_deg
from pynbodyext.calculate.study.table import StudyCell, StudyTable
from pynbodyext.util._integers import is_integer
from pynbodyext.util._module_aliases import legacy_names as _legacy_names

__all__ = ["SpinChange", "spin_flips"]


@dataclass(frozen=True, slots=True)
class SpinChange:
    """One earlier-to-later pair of (snapshot, subhalo) keys.

    Attributes
    ----------
    earlier : tuple of int
        Initial snapshot and subhalo identity.
    later : tuple of int
        Following recorded snapshot and subhalo identity.
    angle_deg : float or None
        Angular separation of the two spin directions, in degrees.
    flipped : bool or None
        Whether the angle strictly exceeds the chosen threshold.
    reason : str or None
        Cause of an unavailable comparison, absent when measured.

    See Also
    --------
    spin_flips : Compare angular momenta in a common frame.

    Notes
    -----
    An angle exactly equal to the threshold is classified as an unchanged state. A missing
    comparison carries no classification.

    Use these keys with the original timeline to inspect the measurements
    and their receipts. Missing comparisons have no angle or classification.

    Examples
    --------
    Use a branch table spins whose J vectors start along +z, −z and +y.

    >>> from pynbodyext.properties import spin_flips
    >>> right_angle = spin_flips(spins, "J")[1]
    >>> assert right_angle.angle_deg == 90 and right_angle.flipped is False
    """

    earlier: tuple[int, int]
    later: tuple[int, int]
    angle_deg: float | None
    flipped: bool | None
    reason: str | None


def _branch_spin(cell: StudyCell) -> tuple[np.ndarray | None, str | None]:
    if not cell.has_value:
        return None, cell.reason or cell.status
    vector = cell.value
    if isinstance(vector, dict):
        vector = vector.get("angular_momentum")
    raw = np.asarray(vector)
    if raw.shape != (3,) or raw.dtype.kind not in "iuf":
        raise ValueError("Expected one real spin vector per snapshot. Select one component and aperture.")
    if units.has_units(vector) and not vector.units.is_dimensionless():
        # Only direction matters. Positive factors of a and h cancel in
        # each snapshot separately, even for a detached comoving vector.
        try:
            vector.units.ratio("Msol kpc km s^-1", a=1, h=1)
        except units.UnitsException as exc:
            raise ValueError("Expected angular momentum units or a dimensionless direction.") from exc
    if not np.isfinite(raw).all() or not raw.any():
        return None, "undefined_spin"
    return raw, None


def spin_flips(
    table: StudyTable, label: str, *, threshold_deg: float = 90.0, max_snapshot_gap: int | None = None
) -> tuple[SpinChange, ...]:
    """Compare successive angular momenta on a detached Study timeline.

    Parameters
    ----------
    table : StudyTable
        Detached main branch with a consistent nonrotating frame.
    label : str
        Angular momentum or global SpinProfile column.
    threshold_deg : float
        Strict angular cut in degrees, default 90.
    max_snapshot_gap : int or None
        Maximum snapshot-number separation, unrestricted by default.

    Returns
    -------
    tuple of SpinChange
        Chronological pairs with angle_deg and flipped. Invalid intervals retain a reason and two
        missing measurements of change.

    See Also
    --------
    event_windows : Align other scalar measurements at confirmed flips.

    Notes
    -----
    For nonzero vectors J1 and J2 the angle is arccos of their normalized dot product in
    degrees. An antiparallel pair differs by 180 degrees.

    Store AngMomVec or an unbinned SpinProfile under *label*. Choose the
    same component, aperture convention and non-rotating axes for every
    snapshot. Independently aligning disks face-on erases the signal.

    The angle must strictly exceed *threshold_deg* to count as a flip.
    Results follow increasing snapshot number, retaining one interval for
    each adjacent pair of recorded nodes. Missing, failed, filtered and
    undefined spins invalidate both adjacent comparisons. The optional
    *max_snapshot_gap* limits separation in snapshot numbers, not time.
    A flip describes an observed change between outputs, with no inferred
    event time or interpolation.

    Examples
    --------
    The preloaded branch spins starts with angular momenta along
    +z, -z and +y in the column J.

    >>> from pynbodyext.properties import spin_flips
    >>> changes = spin_flips(spins, "J")
    >>> assert changes[0].angle_deg == 180 and changes[0].flipped
    >>> assert changes[1].angle_deg == 90 and not changes[1].flipped
    """
    if (
        isinstance(threshold_deg, (bool, np.timedelta64))
        or not isinstance(threshold_deg, (int, float, np.integer, np.floating))
        or not 0 <= threshold_deg <= 180
    ):
        raise ValueError("threshold_deg must be a finite angle between 0 and 180.")
    if max_snapshot_gap is not None and not is_integer(max_snapshot_gap, 1):
        raise ValueError("max_snapshot_gap must be a positive integer.")

    axis = table.timeline
    if axis is None:
        raise ValueError("Spin changes require a StudyTable with a branch timeline.")
    cells = axis._cells_for_label(label)
    spins = ((key, *_branch_spin(cells[key])) for key in reversed(cells))
    changes = []
    for (start, first, left_reason), (end, second, right_reason) in pairwise(spins):
        reason = left_reason or right_reason
        if reason is None and max_snapshot_gap is not None and end[0] - start[0] > max_snapshot_gap:
            reason = "snapshot_gap"
        if first is None or second is None or reason is not None:
            changes.append(SpinChange(start, end, None, None, reason))
        else:
            angle = spin_angle_deg(first, second)
            changes.append(SpinChange(start, end, angle, bool(angle > threshold_deg), None))
    return tuple(changes)


_legacy_names(__name__)
