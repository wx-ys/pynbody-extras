"""The shared logical snapshot address grammar, independent of loading and persistence."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

_LOGICAL = ("sim", "pynbodyext.logical-snapshot/v1")


def require_identifier(value: Any, name: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class LogicalSnapshotIdentity:
    """User-maintained snapshot identity, independent of storage location.

    IDs are literal strings. ``revision=None`` intentionally permits reuse after
    data changes until explicit refresh. ``loader_id`` labels loading options;
    it is not automatically derived from pynbody configuration or plugins.

    Examples
    --------
    Treat a corrected snapshot as a distinct revision of the same timestep.

    >>> from pynbodyext.calculate import LogicalSnapshotIdentity
    >>> original = LogicalSnapshotIdentity("project", "halo", "015", revision="v1")
    >>> corrected = LogicalSnapshotIdentity("project", "halo", "015", revision="v2")
    >>> assert original.signature() != corrected.signature()
    """

    project_id: str
    simulation_id: str
    timestep_id: str
    revision: str | None = None
    loader_id: str = "default"

    def __post_init__(self) -> None:
        for name in ("project_id", "simulation_id", "timestep_id", "loader_id"):
            require_identifier(getattr(self, name), name)
        if self.revision is not None:
            require_identifier(self.revision, "revision")

    def signature(self) -> tuple[Any, ...]:
        """Stable typed identity accepted by the engine, store and SampleTable."""
        return (*_LOGICAL, self.project_id, self.simulation_id, self.timestep_id, self.revision, self.loader_id)


def view_fields(suffix: tuple[Any, ...]) -> tuple[str, str | None]:
    """Validate a view suffix without casting typed halo numbers to strings."""
    if not suffix:
        return "snapshot", None
    family = None
    if len(suffix) in (2, 3) and suffix[0] == "subset":
        if len(suffix) == 3:
            family = suffix[1]
            if family is not None and (type(family) is not str or not family.strip()):
                raise ValueError("subset family must be a nonempty name or None")
    elif len(suffix) == 3 and suffix[0] == "halo" and type(suffix[1]) in (str, int, float, bool):
        if type(suffix[1]) is float and not math.isfinite(suffix[1]):
            raise ValueError("halo numbers must be finite")
    else:
        raise ValueError("unsupported snapshot view suffix")
    if type(suffix[-1]) is not str or re.fullmatch(r"[0-9a-f]{16}", suffix[-1]) is None:
        raise ValueError("view requires the existing particle-index digest")
    return suffix[0], family


@dataclass(frozen=True, slots=True)
class LogicalAddress:
    """A loaded root, optionally followed by a view in that root's index space."""

    identity: LogicalSnapshotIdentity
    selection: str | None
    view: tuple[Any, ...]

    @property
    def root(self) -> tuple[Any, ...]:
        """Return the typed address of the loaded root without its local view."""
        base = self.identity.signature()
        return base if self.selection is None else (*base, "rows", self.selection)


def decode_logical_address(signature: tuple[Any, ...]) -> LogicalAddress | None:
    """Return None for other namespaces. Reject malformed claims in the reserved namespace."""
    if signature[:2] != _LOGICAL:
        return None
    if len(signature) < 7:
        raise ValueError("incomplete configured logical snapshot identity")
    logical = LogicalSnapshotIdentity(*signature[2:7])
    suffix = signature[7:]
    selection = None
    if suffix and suffix[0] == "rows":
        if (
            logical.loader_id == "default"
            or len(suffix) < 2
            or type(suffix[1]) is not str
            or re.fullmatch(r"[0-9a-f]{64}", suffix[1]) is None
        ):
            raise ValueError("partial selection requires a named loader and an ordered row digest")
        selection, suffix = suffix[1], suffix[2:]
    view_fields(suffix)
    return LogicalAddress(logical, selection, suffix)
