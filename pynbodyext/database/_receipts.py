"""Receipt validation and invocation state shared by Database and Study."""

from dataclasses import dataclass

from pynbodyext.calculate.result.signature import CalculatorSignature
from pynbodyext.calculate.store import RecordRef


class DatabasePersistenceError(RuntimeError):
    """Identify an unconfirmed database save and preserve its recovery receipt when available.

    Attributes
    ----------
    result_ref : RecordRef or None
        Exact version associated with the interrupted save, if available.
    operation_id : str
        Identifier of the save operation that requires inspection.

    See Also
    --------
    Database.recover : Validate a known receipt against the owning database.
    StudyPersistenceError : Inspect a study interrupted by an unconfirmed save.

    Notes
    -----
    A commit may have completed even if the caller did not receive confirmation. Inspect the
    operation and retain the exact receipt. Without a receipt the latest cached result
    cannot establish which version belonged to this save.

    Examples
    --------
    >>> from pynbodyext.database import DatabasePersistenceError
    >>> failure = DatabasePersistenceError(None, "save-1")
    >>> assert failure.operation_id == "save-1" and failure.result_ref is None
    """

    def __init__(self, ref: RecordRef | None, operation: str) -> None:
        self.result_ref = ref
        self.operation_id = operation
        super().__init__(
            f"could not finish save {operation}. "
            "Use database.recover(result_ref, operation_id=operation_id) when a receipt exists"
        )


@dataclass(frozen=True)
class _CurrentResult:
    ref: RecordRef
    pending_operation: str | None

    def confirmed_ref(self) -> RecordRef:
        if self.pending_operation is not None:
            raise DatabasePersistenceError(self.ref, self.pending_operation)
        return self.ref


@dataclass
class _Invocation:
    """Tracks actual progress for a Study report independently of cache state."""

    started: bool = False
    run_id: str | None = None
    failed: bool = False
    recipes: tuple[tuple[str, CalculatorSignature], ...] = ()
