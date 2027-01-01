"""One validated, unmodified snapshot per serial Database cache scope."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate.runtime.sim_identity import inherit_root_identity
from pynbodyext.orm.loading import load_snapshot
from pynbodyext.util._particle_fields import ParticleCopy

if TYPE_CHECKING:
    from pynbodyext.orm import AnalysisRepository, LoadedInput, SnapshotLoader


class ParticleCache:
    """Count root reuses and loader attempts, independently of result caching."""

    def __init__(self) -> None:
        self.hits = self.misses = 0
        self._root: LoadedInput | None = None
        self._loader: SnapshotLoader | None = None

    def __repr__(self) -> str:
        return f"ParticleCache(hits={self.hits}, misses={self.misses})"

    def clear(self) -> None:
        """Release the retained snapshot and loader, keeping cumulative counts."""
        self._root = self._loader = None

    def _load(self, repo: AnalysisRepository, input_id: int, location_id: int | None) -> LoadedInput:
        # Even a warm cache must detect ambiguous locations or a rebound loader.
        data, location, logical, loader = repo._prepare_load(input_id, location_id)
        if (
            self._root is not None
            and self._root.input.identity_key == data.identity_key
            and self._root.location.id == location.id
            and self._root.location.uri == location.uri
            and self._loader is loader
        ):
            self.hits += 1
            return self._root
        self.clear()
        self.misses += 1
        self._root = load_snapshot(data, location, logical, loader)
        self._loader = loader
        return self._root


def isolated_root(source: Any, *, for_frame: bool = False) -> Any:
    """Copy fields on demand at root level so all saved indices stay root-relative."""
    # Keep a custom reader's hook. For ordinary sources, rederive warmed
    # columns from this fork's inputs instead of treating them as supplied.
    if type(source).get_copy_on_access_simsnap is SimSnap.get_copy_on_access_simsnap:
        root = ParticleCopy(source)
    else:
        root = source.get_copy_on_access_simsnap()
    root.partial_load = True
    if not for_frame:
        # A full-root fork still denotes the original file. A replayed, transformed
        # frame deliberately keeps pynbody's synthetic name and partial status.
        inherit_root_identity(source, root)
        root.partial_load = (
            source is not source.ancestor
            or source.partial_load
            or getattr(getattr(source, "_load_control", None), "_ids", None) is not None
        )
    return root
