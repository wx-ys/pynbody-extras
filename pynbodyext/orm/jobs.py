"""Versioned root-input recipes; bindings and execution stay in project code."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.recipes import check_default_options, json_object, rebuild_recipe

if TYPE_CHECKING:
    from .records import RecordedRun
    from .repository import AnalysisRepository

JOB_SCHEMA = "pynbodyext.orm.job/v1"
_JOB_FIELDS = frozenset({"schema", "calculator_signature_text", "input_id", "location_id", "store_name", "reuse"})


@dataclass(frozen=True, slots=True)
class JobSpec:
    """An immutable root job in one explicitly supplied metadata repository.

    IDs are local to that repository. Project code must import/register required
    calculator names or aliases before reading or executing a job; class-path-only
    custom calculators are excluded. Reconstruction invokes those trusted types,
    never automatically imports application modules. Only default RunOptions are
    supported. Loader/store bindings, credentials and live snapshots stay outside
    the manifest; scientific parameter strings are preserved without redaction.

    Parameters
    ----------
    calculator_signature_text : str
        A stable, constructible calculator signature JSON string.
    input_id : int
        Positive built-in metadata ID of a registered root snapshot.
    store_name : str
        Nonempty name of an explicitly bound ResultStore.
    location_id : int or None, optional
        Positive built-in ID of the chosen root location. None uses the runner's
        single-location rule.
    reuse : bool, default True
        Reuse the current payload or save a new immutable version when False.
    schema : str, default "pynbodyext.orm.job/v1"
        Exact manifest version. Unknown versions are rejected.

    Returns
    -------
    JobSpec
        Validated recipe and metadata coordinates, ready to execute against a bound
        repository.

    See Also
    --------
    AnalysisRepository.run_input : Execute directly with a live calculator.
    run_study : Schedule several registered roots and measurements in order.

    Notes
    -----
    Round-tripping a job checks its recipe and address syntax. Resolution of the actual
    registered input, location and store occurs when executing against the owning
    repository.

    Examples
    --------
    >>> from pynbodyext.orm import JobSpec
    >>> from pynbodyext.properties import ParamSum
    >>> job = JobSpec.from_calculator(ParamSum("mass"), 1, store_name="results")
    >>> assert JobSpec.from_json(job.to_json()) == job
    """

    calculator_signature_text: str
    input_id: int
    store_name: str
    location_id: int | None = None
    reuse: bool = True
    schema: str = JOB_SCHEMA

    def __post_init__(self) -> None:
        if type(self.schema) is not str or self.schema != JOB_SCHEMA:
            raise ValueError("unsupported job schema")
        for name, value in (("input_id", self.input_id), ("location_id", self.location_id)):
            if name == "location_id" and value is None:
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"job {name} must be a positive built-in integer, excluding bool")
        if type(self.store_name) is not str or not self.store_name.strip():
            raise ValueError("job store_name must be a nonempty built-in string")
        if type(self.reuse) is not bool:
            raise ValueError("job reuse must be a built-in bool")
        rebuild_recipe(json_object(self.calculator_signature_text))

    @classmethod
    def from_calculator(
        cls,
        calculator: CalculatorBase,
        input_id: int,
        *,
        store_name: str,
        location_id: int | None = None,
        reuse: bool = True,
    ) -> JobSpec:
        """Copy a stable recipe and root address without loading or calculating.

        Non-default graph RunOptions fail before signature conversion can discard
        them. The copied signature is checked against explicitly registered types.
        """
        if not isinstance(calculator, CalculatorBase):
            raise TypeError("job recipe must be a CalculatorBase")
        check_default_options(calculator)
        return cls(calculator._checked_signature().to_json(full=True), input_id, store_name, location_id, reuse)

    def to_json(self) -> str:
        """Serialize only the six recipe/address fields; no runtime bindings."""
        return json.dumps(
            {name: getattr(self, name) for name in _JOB_FIELDS}, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @classmethod
    def from_json(cls, text: str) -> JobSpec:
        """Validate strict JSON and trusted recipe types before accepting a job.

        Unknown/missing/duplicate fields, schemas and non-finite constants fail
        here, without repository access or scientific evaluation.
        """
        data = json_object(text)
        if set(data) != _JOB_FIELDS:
            raise ValueError(
                "job JSON requires exactly schema, calculator_signature_text, input_id, location_id, store_name, reuse"
            )
        return cls(**data)

    def execute(self, repo: AnalysisRepository) -> RecordedRun:
        """Rebuild the trusted root recipe and delegate to ``repo.run_input``.

        Type availability is rechecked, and views/selections are rejected before
        loading or Run creation. The runner owns binding/location preflight and
        all later loading, cache reuse, refresh and tracked failure semantics.
        """
        calculator = rebuild_recipe(json_object(self.calculator_signature_text))
        data = repo.get_input(self.input_id)
        if data.kind != "snapshot" or data.parent_id is not None:
            raise ValueError("job v1 requires a registered root snapshot, not a view or selection")
        return repo.run_input(
            calculator, self.input_id, store_name=self.store_name, location_id=self.location_id, reuse=self.reuse
        )
