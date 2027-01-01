"""Pluggable simulation identity for provenance, caching and persistence.

The calculator engine keys in-run cache entries, provenance and stored results on
a simulation identity tuple.  Its first element says how far the identity can be
trusted:

``("sim", ...)``
    A *stable* address: the same simulation object, loaded again in another
    session, gets the same tuple.  Only stable identities may key a persistent
    result store.
``("session", token)``
    Valid in this process only: the default :func:`id_based_sim_identity`, and the
    answer of :func:`snapshot_identity` for anything it cannot address durably.

:func:`snapshot_identity` is the stable provider for pynbody snapshots:

- a snapshot loaded from a file → ``("sim", <absolute path>)``;
- a halo of it → ``("sim", <path>, "halo", <number>, <digest>)``;
- other particle views → ``("sim", <path>, "subset", <family name or None>, <digest>)``.

The *digest* is a hash of the particle indices the sub-snapshot selects from its
file, so a halo is matched by its particles and not only by a catalogue number
that a re-run halo finder may reuse.

What the identity cannot see, and therefore makes session-only: a snapshot with no
file (``pynbody.new``), a partial load or custom reader without a named logical loader,
and a snapshot with a pynbody transformation still applied
(``sim.translate``, ``analysis.center``, a rotation) — its positions are no longer
the file's.  Apply such transformations inside the calculator graph instead
(``ShiftPosTo``, ``AlignVec`` …), where they are part of the calculator signature.
Editing arrays in place (``sim["mass"] *= 2``) is not tracked at all.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Protocol, TypeAlias
from uuid import uuid4

import numpy as np
from pynbody.family import Family
from pynbody.snapshot.copy_on_access import CopyOnAccessSimSnap

from pynbodyext.calculate.interfaces import SESSION_TAG, STABLE_TAG, is_stable_sim_identity
from pynbodyext.calculate.result._encoding import _session_token

__all__ = [
    "SimIdentity",
    "SimIdentityProvider",
    "SESSION_TAG",
    "STABLE_TAG",
    "id_based_sim_identity",
    "snapshot_identity",
    "is_stable_sim_identity",
]


class SimIdentityProvider(Protocol):
    """Maps a simulation object to an identity tuple.

    Stores and SampleTable accept built-in str, bool, int, finite float, None
    and nested tuples. Convert NumPy scalar IDs explicitly. Identity component
    types are significant, unlike calculator-parameter numerical equivalence.

    Examples
    --------
    Use a process-local provider on a transient snapshot sim.

    >>> from pynbodyext.calculate import EvalEngine, id_based_sim_identity
    >>> from pynbodyext.properties import ParamSum
    >>> engine = EvalEngine(sim_identity=id_based_sim_identity)
    >>> assert engine.run(ParamSum("mass"), sim).value == sim["mass"].sum()
    """

    def __call__(self, sim: Any) -> tuple[Any, ...]:
        """Return the identity tuple used to distinguish this simulation input."""
        ...


#: Concrete identity tuple produced by a provider: a tag (:data:`STABLE_TAG` or
#: :data:`SESSION_TAG`) followed by the address.
SimIdentity: TypeAlias = tuple[Any, ...]


def id_based_sim_identity(sim: Any) -> tuple[Any, ...]:
    """Identify snapshots and views by a non-recycled process-local token.

    No input is kept alive by the provider. Pass a stable provider for
    reuse across sessions or for inputs that do not support weak references.

    Examples
    --------
    Keep separate live objects distinct even if their fields agree.

    >>> import pynbody
    >>> from pynbodyext.calculate import id_based_sim_identity
    >>> first, second = pynbody.new(1), pynbody.new(1)
    >>> assert id_based_sim_identity(first) != id_based_sim_identity(second)
    """
    try:
        token = _session_token(sim)
    except TypeError:
        # Without a weak reference the input lifetime cannot be tracked safely.
        token = uuid4().hex
    return (SESSION_TAG, token)


def _is_file_name(filename: Any) -> bool:
    """Whether *filename* names a file, not a placeholder such as ``"<created>"``.

    ``pynbody.new`` names its snapshots ``"<created>"``.  Existence is not checked:
    a multi-file snapshot is named by a prefix that is not itself a file.
    """
    if not filename:
        return False
    text = os.fspath(filename)
    return not (text.startswith("<") and text.endswith(">"))


def _has_transformations(obj: Any) -> bool:
    return bool(getattr(obj, "_transformations", None))


def _unverified_copy(root: Any) -> bool:
    """A native copy's display name cannot identify its source or frozen frame."""
    return isinstance(root, CopyOnAccessSimSnap) and not getattr(root, "_pynbodyext_verified_copy", False)


def inherit_root_identity(source: Any, isolated: Any) -> None:
    """Transfer the filename of a loader-owned root to its isolated calculation copy."""
    isolated._filename = source.filename
    isolated._pynbodyext_verified_copy = (
        source is source.ancestor and not _unverified_copy(source) and not _has_transformations(source)
    )


def particle_index_digest(indices: Any) -> str:
    """Canonical digest shared by live views and captured replay definitions."""
    array = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
    return hashlib.sha256(array.tobytes()).hexdigest()[:16]


def snapshot_identity(sim: Any) -> tuple[Any, ...]:
    """Stable provider for pynbody snapshots: file path, plus halo or particle subset.

    Falls back to :func:`id_based_sim_identity` (a session-only identity) for a
    snapshot without a file, an unaddressed reader or selection, or an active transformation. See the
    module documentation.

    Examples
    --------
    A synthetic snapshot has no stable file address.

    >>> import pynbody
    >>> from pynbodyext.calculate.runtime.sim_identity import snapshot_identity
    >>> from pynbodyext.calculate import id_based_sim_identity
    >>> created = pynbody.new(star=2)
    >>> assert snapshot_identity(created) == id_based_sim_identity(created)
    """
    ancestor = getattr(sim, "ancestor", sim)
    filename: Any = getattr(ancestor, "filename", None)
    if _unverified_copy(ancestor) or not _is_file_name(filename):
        return id_based_sim_identity(sim)
    if _has_transformations(sim) or _has_transformations(ancestor):
        return id_based_sim_identity(sim)

    path = os.path.abspath(os.fspath(filename))
    return _snapshot_view_identity(sim, ancestor, (STABLE_TAG, path))


def _requires_named_loader(root: Any, signature: SimIdentity) -> bool:
    """Replay must reproduce both the particle space and its field/unit conventions."""
    requires_loader = (
        getattr(root, "_requires_explicit_loader", False)
        or getattr(root, "partial_load", False)
        or getattr(root, "incomplete_file_set", False)
        or getattr(getattr(root, "_load_control", None), "_ids", None) is not None
    )
    return bool(requires_loader) and not (
        len(signature) >= 7
        and signature[:2] == (STABLE_TAG, "pynbodyext.logical-snapshot/v1")
        and signature[6] != "default"
    )


def _effective_identity(sim: Any, provider: SimIdentityProvider) -> SimIdentity:
    """Apply the same replay policy to caller-provided identities as to built-in ones."""
    signature = tuple(provider(sim))
    root = getattr(sim, "ancestor", sim)
    if _unverified_copy(root) or _requires_named_loader(root, signature):
        return id_based_sim_identity(sim)
    return signature


def _pinned_provider(
    source: Any, signature: SimIdentity, provider: SimIdentityProvider, *, root_signature: SimIdentity | None = None
) -> SimIdentityProvider:
    """Keep an input and its root at the same revision throughout a run or sample row."""
    root = getattr(source, "ancestor", source)

    def pinned(sim: Any) -> SimIdentity:
        nonlocal root_signature
        if sim is source:
            return signature
        if sim is root:
            if root_signature is None:
                root_signature = _effective_identity(root, provider)
            return root_signature
        return provider(sim)

    return pinned


def _snapshot_view_identity(sim: Any, ancestor: Any, base: tuple[Any, ...]) -> tuple[Any, ...]:
    """Append the existing halo/subset address to a path or logical root identity."""
    if _unverified_copy(ancestor) or _requires_named_loader(ancestor, base):
        return id_based_sim_identity(sim)
    if sim is ancestor:
        return base

    # Pynbody propagates an explicit family constraint through further slices.
    # Never infer one just because every row happens to belong to that family.
    family = getattr(sim, "_unifamily", None)
    halo_number = getattr(sim, "_halo_number", None)
    if family is not None and (
        not isinstance(family, Family) or family not in ancestor.families() or halo_number is not None
    ):
        return id_based_sim_identity(sim)
    digest = particle_index_digest(sim.get_index_list(ancestor))
    if halo_number is not None:
        number = halo_number.item() if isinstance(halo_number, np.generic) else halo_number
        return base + ("halo", number, digest)
    # The old two-component suffix could denote either mode of field access.
    return base + ("subset", family.name if family is not None else None, digest)
