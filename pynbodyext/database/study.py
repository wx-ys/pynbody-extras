"""Database-owned Study definitions and bindings."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from pynbodyext.calculate.interfaces import DATABASE_CONTEXT
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.parameter_state import checked_graph
from pynbodyext.calculate.nodes.recipes import validate_recipe_types
from pynbodyext.calculate.result.enums import ErrorPolicy
from pynbodyext.calculate.result.result import ErrorInfo
from pynbodyext.calculate.result.signature import (
    CalculatorSignature,
    calculator_from_signature,
    calculator_to_signature,
)
from pynbodyext.calculate.store.base import RecordRef
from pynbodyext.calculate.store.identity import sim_identity_key
from pynbodyext.calculate.study.definition import ObjectRef, StudyDefinition, Timeline, check_name, unique_fields
from pynbodyext.calculate.study.table import CellSelector, SavedResultRef, StudyCell, StudyTable
from pynbodyext.orm.models import Catalogue as CatalogueRow, CatalogueObject, DataObject
from pynbodyext.sql import insert_once

from ._receipts import DatabasePersistenceError, _Invocation
from .catalogues import Catalogue, Halo, _number
from .models import StudyDefinitionRow, StudyName
from .objects import Input
from .recipe_queries import signature_of

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from pynbodyext.calculate.interfaces import SavedInput
    from pynbodyext.calculate.study.definition import _StudyColumns

    from ._receipts import _CurrentResult
    from .database import Database


def _study_row(db: Database, db_id: str, obj: Input | ObjectRef) -> tuple[ObjectRef, int]:
    """Freeze a row and count its exact membership in the same metadata read."""
    if isinstance(obj, ObjectRef):
        _, desc = _resolve(db, db_id, obj)
        ref = obj
    elif isinstance(obj, Input) and obj._database is db:
        desc = obj._exact_description()
        locator = (
            ("catalogue", obj.catalogue.key, obj.kind, sim_identity_key((obj.number,)))
            if isinstance(obj, Halo)
            else ("input", obj.key)
        )
        ref = ObjectRef(db_id, desc.signature, locator, obj.name)
    else:
        raise ValueError("study objects must be registered handles or references from this database")
    return ref, desc.root_count if desc.indices is None else len(desc.indices)


def _resolve(db: Database, db_id: str, ref: ObjectRef) -> tuple[Input, SavedInput]:
    if ref.database_id != db_id:
        raise ValueError("study reference belongs to another database")
    with db._repo.session() as session:
        if ref.locator[0] == "input":
            pk = session.scalar(select(DataObject.id).where(DataObject.identity_key == ref.key))
            if pk is None:
                raise KeyError(f"study input is not registered: {ref.key}")
            obj: Input = Input(db, pk, _key=ref.key)
        else:
            _, catalogue_key, kind, typed_id = ref.locator
            row = session.execute(
                select(CatalogueObject.id, CatalogueRow.id)
                .join(CatalogueRow, CatalogueRow.id == CatalogueObject.catalogue_fk)
                .where(
                    CatalogueRow.identity_key == catalogue_key,
                    CatalogueObject.kind == kind,
                    CatalogueObject.typed_object_key == typed_id,
                )
            ).one_or_none()
            if row is None:
                raise KeyError(f"study catalogue object is not registered: {ref.locator}")
            obj = Halo(Catalogue(db, row[1]), row[0], _number(typed_id), kind=kind)
    desc = obj._exact_description()
    if sim_identity_key(desc.signature) != ref.key:
        raise ValueError("study locator no longer resolves to the exact input identity")
    return obj, desc


class _BindingChanged(ValueError):
    """The calculator no longer matches the saved request."""


def _verify_signature(calculator: CalculatorBase, signature: CalculatorSignature, label: str) -> bool:
    """Verify a binding and report whether a saved value can satisfy this live column."""
    actual = calculator_to_signature(calculator)
    graph = checked_graph(calculator, require_portable=True, actual=actual)
    if graph is None or not actual.stable or not actual.same_identity(signature):
        raise _BindingChanged(f"calculator parameters could not be verified against the frozen signature for {label!r}")
    return graph.can_reuse_result(calculator.default_options.default_record_policy)


@dataclass(frozen=True, slots=True)
class StudyPlanCell:
    selector: CellSelector
    action: str
    reason: str


class StudyExecutionError(RuntimeError):
    """Expose a failed calculation cell and the report accumulated before the study stopped.

    Attributes
    ----------
    report : StudyTable
        Invocation table retaining the failure and the status of other requested cells.
    coordinate : CellSelector
        Selected object and calculator label at the failure.

    See Also
    --------
    StudyPersistenceError : Distinguish an unconfirmed metadata operation.
    pynbodyext.StudyTable : Inspect cell status and diagnostics.

    Notes
    -----
    The underlying exception is chained. Later unattempted cells have status not_run. To
    continue after ordinary execution failures, select errors='collect' when running the
    study.

    Examples
    --------
    Use a fresh one-cell study for obj with label mass whose snapshot loader
    raises OSError.

    >>> from pynbodyext.database import StudyExecutionError
    >>> try:
    ...     _ = study.run()
    ... except StudyExecutionError as error:
    ...     cell = error.report.cell(obj, error.coordinate.label)
    >>> assert cell.status == "failed" and cell.ref is None
    """

    def __init__(self, report: StudyTable, coordinate: CellSelector, cause: BaseException) -> None:
        self.report = report
        self.coordinate = coordinate
        super().__init__(f"Study cell {coordinate.label!r} failed: {cause}")


class StudyPersistenceError(RuntimeError):
    """Preserve a stopped database study and any receipt for the interrupted cell.

    Attributes
    ----------
    report : StudyTable
        Partial invocation table including incomplete or unattempted cells.
    coordinate : CellSelector
        Object and calculation where progress stopped.
    run_id : str or None
        Invocation ID when the recording step supplied one.
    receipt : DatabasePersistenceError or None
        Underlying save exception when available.
    result_ref : RecordRef or None
        Pinned recovery reference copied from the receipt.
    operation_id : str or None
        Exact save to recover together with result_ref, including for cache hits.

    See Also
    --------
    DatabasePersistenceError : Check the underlying save operation.
    Database.recover : Validate and finish a known pending save.

    Notes
    -----
    This failure stops a study even in collect mode. A cell interrupted after starting
    carries no confirmed result link. A separate receipt can survive and recovering it
    leaves the previously returned report unchanged.

    Examples
    --------
    Use a fresh one-cell study for obj with label mass. Here finalizing
    the save fails after the immutable version has been stored.

    >>> from pynbodyext.database import StudyPersistenceError
    >>> try:
    ...     _ = study.run(errors="collect")
    ... except StudyPersistenceError as error:
    ...     cell, receipt = error.report.cell(obj, "mass"), error.result_ref
    >>> assert cell.status == "incomplete" and cell.ref is None and receipt is not None
    """

    def __init__(self, report: StudyTable, coordinate: CellSelector, run_id: str | None, cause: Exception) -> None:
        self.report = report
        self.coordinate = coordinate
        self.run_id = run_id
        self.receipt = cause if isinstance(cause, DatabasePersistenceError) else None
        self.result_ref = None if self.receipt is None else self.receipt.result_ref
        self.operation_id = None if self.receipt is None else self.receipt.operation_id
        super().__init__(f"Study stopped at {coordinate.label!r}: {cause}")


class Studies:
    """Named immutable definitions in the owning database."""

    def __init__(self, database: Database, database_id: str) -> None:
        self._database = database
        self._database_id = database_id

    def __iter__(self) -> Any:
        """Iterate over saved study names in ascending order."""
        self._database._check()
        with self._database._repo.session() as session:
            return iter(list(session.scalars(select(StudyName.name).order_by(StudyName.name))))

    def __getitem__(self, name: str) -> Study:
        """Load a named study after verifying its definition digest and database ownership."""
        self._database._check()
        with self._database._repo.session() as session:
            row = session.execute(
                select(StudyDefinitionRow.digest, StudyDefinitionRow.definition_json)
                .join(StudyName, StudyName.digest == StudyDefinitionRow.digest)
                .where(StudyName.name == name)
            ).one_or_none()
        if row is None:
            raise KeyError(name)
        definition = StudyDefinition.from_dict(json.loads(row.definition_json, object_pairs_hook=unique_fields))
        if definition.id != row.digest or definition.database_id != self._database_id:
            raise ValueError("saved Study definition integrity or ownership mismatch")
        return Study(self._database, definition)


class Study:
    """A frozen input × calculation request bound to its owning Database."""

    def __init__(
        self, database: Database, definition: StudyDefinition, bindings: Mapping[str, CalculatorBase] | None = None
    ) -> None:
        self._database = database
        self._definition = definition
        self._bindings = dict(bindings or {})
        if self._bindings:
            self._check_bindings(self.calculations)

    @classmethod
    def create(
        cls,
        db: Database,
        objects: Iterable[Input | ObjectRef],
        calculations: Mapping[str, CalculatorBase | CalculatorSignature | str],
        *,
        timeline: Timeline | None = None,
    ) -> Study:
        """Freeze the ordered object references and named calculation signatures with an optional timeline."""
        database_id = db.database_id
        refs = tuple(_study_row(db, database_id, source)[0] for source in objects)
        columns = []
        bindings = {}
        for label, calculator in calculations.items():
            if isinstance(calculator, (CalculatorSignature, str)):
                signature = signature_of(calculator)
            elif isinstance(calculator, CalculatorBase):
                signature = calculator_to_signature(calculator)
                bindings[label] = calculator
            else:
                raise TypeError("study calculations must be calculators, signatures or readable signature keys")
            columns.append((label, signature.to_json(full=True)))
        return cls(db, StudyDefinition(database_id, refs, tuple(columns), timeline), bindings)

    def _batches(
        self, objects: Iterable[Input | ObjectRef], batch_size: int, max_particles: int | None
    ) -> Iterator[Study]:
        """Use the same frozen columns and live bindings for each independent batch."""
        db_id = self._definition.database_id
        rows: list[ObjectRef] = []
        total = 0

        def freeze() -> Study:
            self._database._check()
            definition = StudyDefinition(db_id, tuple(rows), self._definition.columns)
            return Study(self._database, definition, self._bindings)

        for source in objects:
            ref, count = _study_row(self._database, db_id, source)
            if rows and max_particles is not None and total + count > max_particles:
                yield freeze()
                rows.clear()
                total = 0
            rows.append(ref)
            total += count
            if len(rows) == batch_size or (max_particles is not None and total >= max_particles):
                yield freeze()
                rows.clear()
                total = 0
        if rows:
            yield freeze()

    @property
    def timeline(self) -> Timeline | None:
        """The original ordered branch and gap reasons, if selected from a tree."""
        return self._definition.timeline

    @property
    def objects(self) -> tuple[ObjectRef, ...]:
        """Return the ordered object references fixed by the study definition."""
        return self._definition.objects

    @property
    def calculations(self) -> Mapping[str, CalculatorSignature]:
        """Return a read-only mapping from study column labels to calculator signatures."""
        return self._definition.calculations

    @property
    def definition_id(self) -> str:
        """Return the digest identifying this frozen study definition."""
        return self._definition.id

    def _check_bindings(self, signatures: Mapping[str, CalculatorSignature]) -> set[str]:
        fresh = set()
        for label, calculator in self._bindings.items():
            if label not in signatures:
                raise KeyError(f"unknown study column {label!r}")
            if not isinstance(calculator, CalculatorBase):
                raise TypeError("study bindings must be calculators")
            if not _verify_signature(calculator, signatures[label], label):
                fresh.add(label)
        return fresh

    def bind_calculators(self, calculations: Mapping[str, CalculatorBase]) -> Study:
        """Return a binding of the same definition to exact live calculators."""
        bindings = {**self._bindings, **calculations}
        return Study(self._database, self._definition, bindings)

    def save(self, *, name: str) -> str:
        """Atomically bind a name to this immutable definition and return its digest."""
        check_name(name)
        db = self._database
        db._check_write()
        definition = self._definition._export()
        digest, text = definition.digest, definition.text
        with db._repo.session() as session, session.begin():
            session.execute(insert_once(session, StudyDefinitionRow).values(digest=digest, definition_json=text))
            row = session.get(StudyDefinitionRow, digest)
            if row is None or row.definition_json != text:
                raise ValueError("saved definition digest conflicts with its content")
            session.execute(insert_once(session, StudyName).values(name=name, digest=digest, created_at=time.time()))
            saved = session.get(StudyName, name)
            if saved is None or saved.digest != digest:
                raise ValueError(f"study name {name!r} already refers to a different definition")
        return digest

    def _mode(self, mode: str | None) -> str:
        self._database._check()
        context = DATABASE_CONTEXT.get()
        if mode is None:
            mode = context[1] if context is not None and context[0] is self._database else "auto"
        if mode not in ("manual", "auto", "refresh"):
            raise ValueError("mode must be manual, auto or refresh")
        return mode

    def _grid(self, columns: _StudyColumns) -> dict[tuple[str, str], CellSelector]:
        digest = self._definition._export(columns).digest
        return {
            (key, label): CellSelector(self._definition.database_id, digest, key, label, sig_hash)
            for key in (obj.key for obj in self.objects)
            for label, sig_hash in columns.hashes.items()
        }

    def _sources(self, *, retain: set[str]) -> dict[str, tuple[Input, SavedInput]]:
        """Validate every locator, retaining particle indices only for selected rows."""
        sources = {}
        for ref in self.objects:
            source = _resolve(self._database, self._definition.database_id, ref)
            if ref.key in retain:
                sources[ref.key] = source
        return sources

    def _cache_refs(
        self, coordinates: Iterable[tuple[str, str]], hashes: Mapping[str, str], fresh: set[str]
    ) -> dict[tuple[str, str], _CurrentResult | None]:
        by_key = {obj.key: obj for obj in self.objects}
        addresses = {
            (key, label): RecordRef(by_key[key].signature, hashes[label])
            for key, label in coordinates if label not in fresh
        }
        pinned = self._database._current_refs(addresses.values())
        return {coordinate: pinned.get(ref.cache_key) for coordinate, ref in addresses.items()}

    def _check_recipe(self, label: str, columns: _StudyColumns, checked: set[str]) -> bool:
        """Return true only for the first observation of a missing recipe."""
        if label in checked:
            return False
        repo = self._database._repo
        with repo.session() as session:
            row = repo._find_recipe_in(session, columns.hashes[label], columns.signatures[label])
        checked.add(label)
        return row is None

    def _prepare_root(self, desc: SavedInput, ready_roots: set[str] | None = None) -> None:
        db = self._database
        root_key = sim_identity_key(desc.root_signature)
        if ready_roots is None or root_key not in ready_roots:
            db._repo._prepare_load(db._root_id(root_key), None)
            if ready_roots is not None:
                ready_roots.add(root_key)

    def _prepare_column(
        self, label: str, signature: CalculatorSignature, calculators: dict[str, CalculatorBase] | None = None
    ) -> None:
        """Plan a frozen column without constructing it, or bind it once for execution."""
        if calculators is not None and label in calculators:
            return
        # _check_bindings has validated live columns for this preflight. Only
        # newly reconstructed calculators still need a signature check here.
        calculator = self._bindings.get(label)
        if calculator is None:
            if not signature.constructible:
                raise ValueError("nonconstructible calculator needs an exact live binding")
            validate_recipe_types(signature)
            if calculators is None:
                return
            calculator = calculator_from_signature(signature)
            if not isinstance(calculator, CalculatorBase):
                raise ValueError("reconstructed calculator does not match its frozen signature")
            _verify_signature(calculator, signature, label)
        if calculator._resolve_run_options().errors == ErrorPolicy.COLLECT_PARTIAL:
            raise ValueError("Study cannot treat collect_partial as whole-cell success")
        if calculators is not None:
            calculators[label] = calculator

    def plan(self, *, mode: str | None = None) -> tuple[StudyPlanCell, ...]:
        """Inspect cache and binding metadata without constructing or loading anything."""
        mode = self._mode(mode)
        columns = self._definition._columns()
        fresh = self._check_bindings(columns.signatures)
        grid = self._grid(columns)
        current = self._cache_refs(grid, columns.hashes, fresh) if mode == "auto" else {}
        reasons = []
        refs = {obj.key: obj for obj in self.objects}
        prepared: set[str] = set()
        checked: set[str] = set()
        ready_roots: set[str] = set()
        previous_key = None
        for coordinate, selector in grid.items():
            key, label = coordinate
            try:
                if mode != "manual":
                    self._database._check_write()
                    self._check_recipe(label, columns, checked)
                if key != previous_key:
                    _, desc = _resolve(self._database, self._definition.database_id, refs[key])
                    previous_key = key
                cached = current.get(coordinate)
                if cached is not None:
                    cached.confirmed_ref()
                    action, reason = "reuse", "current saved version"
                else:
                    self._prepare_root(desc, ready_roots)
                    if label not in prepared:
                        self._prepare_column(label, columns.signatures[label])
                        prepared.add(label)
                    action = "compute"
                    reason = "explicit recomputation" if mode != "auto" or label in fresh else "no current result"
            except (
                KeyError,
                ValueError,
                TypeError,
                PermissionError,
                NotImplementedError,
                DatabasePersistenceError,
            ) as exc:
                action, reason = "blocked", str(exc)
            reasons.append(StudyPlanCell(selector, action, reason))
        return tuple(reasons)

    def _report(
        self,
        origin: str,
        started: float,
        outcomes: Mapping[tuple[str, str], StudyCell],
        *,
        mode: str | None = None,
        errors: str | None = None,
        missing: str | None = None,
    ) -> StudyTable:
        return StudyTable(
            self._definition,
            origin,
            started,
            max(started, time.time()),
            mode,
            errors,
            missing,
            tuple(obj.key for obj in self.objects),
            outcomes,
        )

    def collect(self, *, missing: str = "raise") -> StudyTable:
        """Capture the current result versions, then read those exact values."""
        self._database._check()
        if missing not in ("raise", "keep"):
            raise ValueError("missing must be raise or keep")
        started = time.time()
        self._sources(retain=set())
        columns = self._definition._columns()
        current = self._cache_refs(self._grid(columns), columns.hashes, fresh=set())
        outcomes = {}
        db = self._database
        for coordinate, cached in current.items():
            if cached is None:
                outcomes[coordinate] = StudyCell("missing", reason="no current result")
            else:
                ref = cached.confirmed_ref()
                record = db._read_version(ref, columns.signatures[coordinate[1]])
                # Collect only the public value, without constructing the recipe.
                outcomes[coordinate] = StudyCell(
                    "succeeded",
                    db._store.codec.decode(record.value),
                    SavedResultRef(self._definition.database_id, ref),
                    from_store=True,
                )
        absent = [coordinate for coordinate, cell in outcomes.items() if cell.status == "missing"]
        if absent and missing == "raise":
            raise KeyError(f"missing Study results for {absent!r}")
        return self._report("collect", started, outcomes, missing=missing)

    def _selection(
        self, grid: Mapping[tuple[str, str], CellSelector], cells: Iterable[CellSelector] | None
    ) -> list[tuple[str, str]]:
        if cells is None:
            return list(grid)
        selected: set[tuple[str, str]] = set()
        for cell in cells:
            if not isinstance(cell, CellSelector):
                raise TypeError("Study cell selectors must come from StudyTable.cells()")
            coordinate = cell.input_key, cell.label
            if grid.get(coordinate) != cell or coordinate in selected:
                raise ValueError("unknown, repeated or foreign Study cell selector")
            selected.add(coordinate)
        return [coordinate for coordinate in grid if coordinate in selected]

    def _preflight(
        self,
        ordered: list[tuple[str, str]],
        mode: str,
        sources: Mapping[str, tuple[Input, SavedInput]],
        columns: _StudyColumns,
        fresh: set[str],
    ) -> tuple[dict[str, CalculatorBase], tuple[tuple[str, CalculatorSignature], ...], set[tuple[str, str]]]:
        db = self._database
        current = self._cache_refs(ordered, columns.hashes, fresh) if mode == "auto" else {}
        calculators: dict[str, CalculatorBase] = {}
        checked: set[str] = set()
        missing: dict[str, CalculatorSignature] = {}
        ready_roots: set[str] = set()
        for coordinate in ordered:
            key, label = coordinate
            signature = columns.signatures[label]
            if mode != "manual" and self._check_recipe(label, columns, checked):
                missing[columns.hashes[label]] = signature
            cached = current.get(coordinate)
            if cached is not None:
                db._read_version(cached.confirmed_ref(), signature)
            else:
                try:
                    self._prepare_root(sources[key][1], ready_roots)
                    self._prepare_column(label, signature, calculators)
                except (ValueError, TypeError, KeyError, ImportError) as exc:
                    raise ValueError(f"Study cell {label!r} is blocked for {key}: {exc}") from exc
        # Remember which cells skipped preparation, never reuse an old pointer.
        return calculators, tuple(missing.items()), {key for key, ref in current.items() if ref is not None}

    def _execute_cell(
        self,
        source: Input,
        desc: SavedInput,
        label: str,
        signature: CalculatorSignature,
        mode: str,
        calculators: dict[str, CalculatorBase],
        invocation: _Invocation,
        *,
        preflight_hit: bool,
    ) -> StudyCell:
        db = self._database

        def prepare() -> None:
            self._prepare_root(desc)
            self._prepare_column(label, signature, calculators)

        def compute() -> Any:
            loaded = db._load_description(desc)
            calculator = calculators[label]
            _verify_signature(calculator, signature, label)
            options = calculator._resolve_run_options()
            if options.errors == ErrorPolicy.COLLECT_PARTIAL:
                raise _BindingChanged("Study cannot treat collect_partial as whole-cell success")
            options.errors = ErrorPolicy.RAISE
            return loaded, calculator, options

        if label in self._bindings:
            reusable = _verify_signature(self._bindings[label], signature, label)
            if mode == "auto" and not reusable:
                mode = "refresh"
        result = db._coordinate(
            desc, signature, mode, compute, source=source, invocation=invocation, prepare=prepare if preflight_hit else None
        )
        return StudyCell(
            "succeeded", result.value, self._scoped_ref(result.store_ref), invocation.run_id, result.from_store
        )

    def run(
        self, *, mode: str | None = None, errors: str = "raise", cells: Iterable[CellSelector] | None = None
    ) -> StudyTable:
        """Run selected cells serially, sharing the single-object result cache."""
        started = time.time()
        db = self._database
        mode = self._mode(mode)
        if errors not in ("raise", "collect"):
            raise ValueError("errors must be raise or collect")
        if mode != "manual":
            db._check_write()
        columns = self._definition._columns()
        fresh = self._check_bindings(columns.signatures)
        grid = self._grid(columns)
        ordered = self._selection(grid, cells)
        outcomes = dict.fromkeys(grid, StudyCell("not_run"))

        def report() -> StudyTable:
            return self._report("run", started, outcomes, mode=mode, errors=errors)

        if not ordered:
            return report()
        sources = self._sources(retain={key for key, _ in ordered})
        calculators, recipes, preflight_hits = self._preflight(ordered, mode, sources, columns, fresh)
        for coordinate in ordered:
            selector = grid[coordinate]
            key, label = coordinate
            source, desc = sources[key]
            signature = columns.signatures[label]
            # Recheck missing columns in the first Run transaction. Later cells
            # still validate their own recipe and get a Run only when attempted.
            invocation = _Invocation(recipes=recipes)
            recipes = ()

            try:
                outcomes[coordinate] = self._execute_cell(
                    source, desc, label, signature, "refresh" if mode == "auto" and label in fresh else mode,
                    calculators, invocation, preflight_hit=coordinate in preflight_hits
                )
            except Exception as exc:
                if invocation.failed or mode == "manual" and invocation.started:
                    outcomes[coordinate] = StudyCell(
                        "failed", run_id=invocation.run_id, _error=ErrorInfo(type(exc).__name__, str(exc))
                    )
                    if errors == "collect" and not isinstance(exc, _BindingChanged):
                        continue
                    raise StudyExecutionError(report(), selector, exc) from exc
                if invocation.started:
                    receipt = exc.result_ref if isinstance(exc, DatabasePersistenceError) else None
                    outcomes[coordinate] = StudyCell(
                        "incomplete",
                        run_id=invocation.run_id,
                        reason=f"{type(exc).__name__}: {exc}",
                        recovery_ref=self._scoped_ref(receipt),
                    )
                raise StudyPersistenceError(report(), selector, invocation.run_id, exc) from exc
            except (KeyboardInterrupt, SystemExit) as exc:
                if invocation.started:
                    outcomes[coordinate] = StudyCell("incomplete", run_id=invocation.run_id, reason=type(exc).__name__)
                exc.__dict__["report"] = report()
                raise
        return report()

    def _scoped_ref(self, ref: RecordRef | None) -> SavedResultRef | None:
        return None if ref is None else SavedResultRef(self._definition.database_id, ref)
