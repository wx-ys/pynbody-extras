"""Run receipts and explicit failure/recovery information."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pynbodyext.calculate.result.result import Result
    from pynbodyext.calculate.store import RecordRef

    from .models import Run


@dataclass(frozen=True)
class RecordedRun:
    """Pair the metadata of one invocation with its calculation result.

    Attributes
    ----------
    run : Run
        Metadata row identifying the invocation and store.
    result : Result
        Evaluated or reused value and associated execution information.

    See Also
    --------
    AnalysisRepository.run_input : Load and execute one registered snapshot.

    Notes
    -----
    A collected calculation error can return a failed run. Check status before using the
    value or following the result link. Reusing a saved version still records a new
    invocation.

    Examples
    --------
    Assume repo is an AnalysisRepository bound to a store named results.
    Its registered snapshot root_id loads two particles of 2 and 4 Msol.

    >>> from pynbodyext.properties import ParamSum
    >>> recorded = repo.run_input(ParamSum("mass"), root_id, store_name="results")
    >>> assert recorded.run.status == "succeeded" and float(recorded.result.value) == 6
    """
    run: Run
    result: Result


@dataclass(frozen=True)
class AssociationIssue:
    """Report an inconsistency found while checking a stored run association.

    Attributes
    ----------
    run_id : str
        Identifier of the affected invocation.
    code : str
        Machine-readable problem category.
    detail : str
        Explanation for diagnosis before recovery.

    See Also
    --------
    AnalysisRepository.audit : Inspect links without decoding scientific values.

    Notes
    -----
    The unfinished code indicates an outstanding run that requires inspection. It alone
    cannot identify a payload version or authorize deletion.

    Examples
    --------
    >>> from pynbodyext.orm import AssociationIssue
    >>> issue = AssociationIssue("r1", "unfinished", "check finalization")
    >>> assert [x.run_id for x in [issue] if x.code == "unfinished"] == ["r1"]
    """
    run_id: str
    code: str
    detail: str


class RunExecutionError(RuntimeError):
    """Identify a recorded run that failed during loading, calculation or result storage.

    Attributes
    ----------
    run_id : str
        Committed metadata ID of the failed invocation.

    See Also
    --------
    AnalysisRepository.get_run : Inspect the recorded failure.
    RunPersistenceError : Handle uncertainty in the metadata update itself.

    Notes
    -----
    The underlying exception is chained as __cause__. A recorded failure can be diagnosed by
    its run ID. Retrying creates a distinct run.

    Examples
    --------
    Use repo with a registered root_id, a results store and a bound loader
    that raises OSError on access.

    >>> from pynbodyext.orm import RunExecutionError
    >>> from pynbodyext.properties import ParamSum
    >>> try:
    ...     _ = repo.run_input(ParamSum("mass"), root_id, store_name="results")
    ... except RunExecutionError as error:
    ...     failed = repo.get_run(error.run_id)
    >>> assert failed.status == "failed" and failed.result_link is None
    """

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        super().__init__(f"execution failed for run {run_id}")


class RunPersistenceError(RuntimeError):
    """Preserve a run ID and any available payload receipt after metadata finalization fails.

    Attributes
    ----------
    run_id : str
        Metadata identifier to inspect before recovery.
    result_ref : RecordRef or None
        Pinned version when a saved or reused result is available.
    result : Result or None
        Returned calculation result when execution reached that point.

    See Also
    --------
    AnalysisRepository.get_run : Inspect current status.
    AnalysisRepository.finish_run : Attach a known matching receipt explicitly.

    Notes
    -----
    A failed status update can leave a running row even when no result exists. A failure
    after a payload write can leave an unlinked version. Check the recorded status before
    using an exact receipt. Never infer the interrupted version from a current cache lookup.

    Examples
    --------
    Use repo with a results store and registered root_id. In this failure
    example finish_run raises after the store has returned a pinned receipt.

    >>> from pynbodyext.orm import RunPersistenceError
    >>> from pynbodyext.properties import ParamSum
    >>> try:
    ...     _ = repo.run_input(ParamSum("mass"), root_id, store_name="results")
    ... except RunPersistenceError as error:
    ...     retained = error.result_ref
    >>> assert retained is not None and retained.version_id is not None
    """

    def __init__(self, run_id: str, *, result_ref: RecordRef | None = None, result: Result | None = None) -> None:
        self.run_id = run_id
        self.result_ref = result_ref
        self.result = result
        super().__init__(f"could not finalize run {run_id}; inspect its status before explicit recovery")
