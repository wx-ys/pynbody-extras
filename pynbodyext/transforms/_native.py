"""Guard the writes made by pynbody translations and rotations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, cast

import numpy as np
from pynbody.array import IndexedSimArray, SimArray
from pynbody.transformation import GenericTranslation, Rotation, Transformation

from pynbodyext.calculate import TransformBase

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pynbodyext.calculate import CalcRuntime, ExecutionContext, TransformRuntime

_Handle = TypeVar("_Handle", GenericTranslation, Rotation)
_Entry = tuple[Any, SimArray]


def _rotation_fields(sim: Any) -> Iterator[Any]:
    """Mirror Rotation._transform, including family-only vectors on the target view."""
    keys = sim.keys()
    for name in keys:
        array = sim[name]
        if not array.derived and array.shape[1:] == (3,):
            yield array
    for family in sim.families():
        view = sim[family]
        for name in set(view.keys()).difference(keys):
            array = view[name]
            if not array.derived and array.shape[1:] == (3,):
                yield array


def _capture(sim: Any, field: str | None) -> list[_Entry]:
    arrays = list(_rotation_fields(sim)) if field is None else [sim[field]]
    for array in arrays:
        storage = array.base if isinstance(array, IndexedSimArray) else array
        if not storage.flags.writeable:
            raise ValueError(f"Cannot transform read-only field {array.name!r}")
    return [(array, array.copy()) for array in arrays]


def _unchanged(array: Any, original: SimArray, handle: GenericTranslation | Rotation) -> bool:
    """Keep explicit field edits and unit changes under native inverse semantics."""
    if array.units != original.units:
        return False
    if isinstance(handle, Rotation):
        expected = np.dot(handle.matrix, np.asarray(original).T).T.astype(original.dtype, copy=False)
    else:
        # Repeat the original in-place rounding without dirtying the live field.
        expected = SimArray(np.array(original), original.units, sim=array.sim)
        expected += handle.shift
    return np.array_equal(np.asarray(array), np.asarray(expected), equal_nan=True)


def _restore(entries: list[_Entry], primary: BaseException | None = None) -> None:
    """A failure to restore one field must not prevent restoring the others."""
    error = primary
    for array, original in entries:
        try:
            array[:] = original
        except BaseException as exc:
            if error is None:
                error = exc
            else:
                error.add_note(f"Could not restore field {array.name!r}: {exc}")
    if primary is None and error is not None:
        raise error


def _before_revert(saved: dict[Any, Any], handle: GenericTranslation | Rotation) -> list[_Entry]:
    entries: list[_Entry] = saved.pop(handle, [])
    previous = handle._previous_transformation
    if previous is None:
        return [(a, old) for a, old in entries if _unchanged(a, old, handle)]

    # A failed bare chain is still ours. One native revert unwinds all its
    # steps. Restore in the same order, earliest entry last. Interleaved
    # untracked steps need native inverse semantics.
    tracked = True
    while previous is not None:
        tracked = tracked and previous in saved
        entries.extend(saved.pop(previous, ()))
        previous = previous._previous_transformation
    return entries if tracked else []


class _NativeTransform(TransformBase[_Handle]):
    """Save affected rows before a native write, keeping native handles intact."""

    _translation_field: ClassVar[str | None] = None

    def compute(self, runtime: CalcRuntime, params: Any) -> _Handle:
        """Protect the interval between the first native write and handle delivery."""
        target = cast("TransformRuntime", runtime).target
        sim = target.sim if isinstance(target, Transformation) else target
        previous = sim.current_transformation()
        entries = _capture(sim, self._translation_field)
        try:
            handle = super().compute(runtime, params)
            owner = runtime.input.transform_owner
            if owner is not None and owner.restore and self.is_revertible(handle):
                runtime.ctx.mutation.native_restore[handle] = entries
            return handle
        except BaseException as primary:
            # pynbody writes arrays before it registers the new handle. Even a
            # partially applied rotation must restore the caller's outer frame.
            try:
                current = sim.current_transformation()
                if current is not None and current is not previous:
                    sim._deregister_transformation(current)
                if previous is not None and sim.current_transformation() is not previous:
                    sim._register_transformation(previous)
            except BaseException as exc:
                primary.add_note(f"Could not restore the native transformation stack: {exc}")
            _restore(entries, primary)
            raise

    def cleanup(self, ctx: ExecutionContext, handle: _Handle) -> None:
        """Respect native stack order and lazy fields, then repair lossy round trips."""
        active = handle.sim.current_transformation() is handle
        entries: list[_Entry] = []
        try:
            entries = _before_revert(ctx.mutation.native_restore, handle)
        finally:
            try:
                super().cleanup(ctx, handle)
            except BaseException as primary:
                # A failed inverse can leave a half-written field after deregistration.
                # Never overwrite a newer, explicitly retained frame.
                if active and handle.sim.current_transformation() is not handle:
                    _restore(entries, primary)
                raise
        _restore(entries)
