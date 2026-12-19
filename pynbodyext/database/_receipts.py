"""Receipt validation and invocation state shared by Database and Study."""

from dataclasses import dataclass

from pynbodyext.calculate.result.signature import CalculatorSignature
from pynbodyext.calculate.store import RecordRef


class DatabasePersistenceError(RuntimeError):
    """An exact receipt survives metadata failure and can be recovered explicitly."""

    def __init__(self, ref: RecordRef | None, operation: str) -> None:
        self.result_ref = ref
        self.operation_id = operation
        super().__init__(f"could not finish save {operation}; use database.recover(result_ref) when a receipt exists")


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
    recipes: tuple[CalculatorSignature, ...] = ()
