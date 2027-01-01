"""Coordinate calculation results, metadata and reloadable inputs."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable, Iterator, Mapping  # noqa: TC003 - runtime study_batches annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pynbody
from sqlalchemy import delete, inspect, select
from sqlalchemy.engine import URL  # noqa: TC002 - runtime Database constructor annotations

from pynbodyext.calculate.interfaces import DATABASE_CONTEXT, SavedInput, is_stable_sim_identity
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - runtime study_batches annotations
from pynbodyext.calculate.result.signature import CalculatorSignature
from pynbodyext.calculate.runtime.engine import execute
from pynbodyext.calculate.runtime.logical_identity import ConfiguredSnapshotIdentity, LogicalSnapshotIdentity
from pynbodyext.calculate.runtime.persistence import capture_input, validate_particle_space
from pynbodyext.calculate.runtime.sim_identity import particle_index_digest, snapshot_identity
from pynbodyext.calculate.store import RecordRef
from pynbodyext.calculate.store.base import ResultRecord, SignatureMismatchError
from pynbodyext.calculate.store.codec import ValueCodec, external_outputs
from pynbodyext.calculate.store.identity import sim_identity_key
from pynbodyext.calculate.study.definition import ObjectRef  # noqa: TC001 - runtime study_batches annotations
from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.orm import AnalysisRepository
from pynbodyext.orm.loading import parse_input_identity
from pynbodyext.orm.models import Base as OrmBase, DataLocation, DataObject, ResultLink, Run, Selection
from pynbodyext.orm.selections import SELECTION_SCHEMA, SelectionSpec, descriptor_key, materialize_indices
from pynbodyext.sql import CheckpointResult, SQLAlchemyResultStore, SQLBackend, SQLiteFile, backend_for, open_database

from ._query_batch import key_batches
from ._receipts import DatabasePersistenceError, _CurrentResult
from .member_models import StagedMemberInput
from .member_storage import (
    publish_observations,
    same_measurement,
    stage_observations,
    stage_republished_observations,
)
from .models import (
    Base,
    DatabaseNamespace,
    InputInfo,
    ObjectSelection,
    ResultAlias,
    ResultSummary,
    SaveOperation,
)
from .objects import Input
from .particle_cache import ParticleCache, isolated_root
from .study import Studies, Study
from .visualization import VisualizationDiscovery, summarize, visual_outputs

if TYPE_CHECKING:
    from pynbodyext.calculate.store.base import _VerifiedRecord

    from ._receipts import _Invocation
    from .catalogues import Catalogue, Catalogues
    from .members import Members
    from .trees import StoredTree


def encode_input(value: SavedInput, *, selection_id: int | None = None) -> str:
    if (value.indices is None) != (selection_id is None):
        raise ValueError("particle selection requires an exact index block")
    data = asdict(value if selection_id is None else replace(value, indices=None))
    if selection_id is not None:
        data["indices_selection_id"] = selection_id
    return json.dumps(data, sort_keys=True)


def decode_input(text: str, session: Any) -> tuple[SavedInput, Selection | None]:
    """Keep the referenced block so replay validates the exact row it consumed."""
    value = json.loads(text)
    selection = None
    if value["indices"] is not None:
        raise ValueError("particle selection requires an exact index block")
    if "indices_selection_id" in value:
        selection_id = value.pop("indices_selection_id")
        if type(selection_id) is not int:
            raise ValueError("invalid index block in particle selection description")
        selection = session.get(Selection, selection_id)
        if selection is None:
            raise ValueError("missing particle selection index block")
        spec = json.loads(selection.definition_json)
        if not isinstance(spec, dict) or spec.get("kind") != "indices" or not isinstance(spec.get("indices"), list):
            raise ValueError("particle selection requires an exact index block")
        value["indices"] = tuple(spec["indices"])
    for key in ("signature", "root_signature", "unit_basis"):
        value[key] = tuple(value[key])
    return SavedInput(**value), selection


def _value_summary(result: Any, signature: CalculatorSignature) -> dict[str, Any]:
    value = result.value
    summary: dict[str, Any] = {"type": type(value).__name__, **summarize(value, signature, result._save_methods)}
    if "viz" not in summary:
        summary["shape"] = list(getattr(value, "shape_bins", getattr(value, "shape", ())))
        summary["units"] = str(getattr(value, "units", ""))
    return summary


def _record_summary(summary: dict[str, Any], record: ResultRecord, codec: ValueCodec) -> str:
    summary.update(saved_at=record.created_at, calculator=record.pretty_key)
    array = summary.pop("_array", None)
    if array is not None or "viz" in summary or "viz_outputs" in summary:
        files = dict(external_outputs(record.value))
        if array is not None and () in files:
            summary["viz"] = {"kind": "array", "output": [], **array}
            summary["units"] = array["units"] or ""
        for product in visual_outputs(summary):
            if encoded := files.get(tuple(product["output"])):
                product.update(storage="hdf5", external=encoded["descriptor"])
    if grids := codec.bin_summaries(record.value):
        summary["grids"] = grids
    return json.dumps(summary)


def _verified_summary(session: Any, ref: RecordRef, input_id: int) -> ResultSummary | None:
    summary = session.get(ResultSummary, ref.version_id)
    if summary is not None and (
        summary.input_id != input_id
        or summary.calculator_hash != ref.calculator_signature_hash
        or RecordRef.from_json(summary.ref_json) != ref
    ):
        raise ValueError("saved result summary conflicts with its receipt")
    return summary


def _operation_ref(op: SaveOperation, expected: RecordRef | None, *, producer_only: bool) -> RecordRef:
    if op.ref_json is None:
        raise ValueError("save has no exact receipt")
    ref = RecordRef.from_json(op.ref_json)
    if expected is not None and expected != ref:
        raise ValueError("operation does not match the supplied receipt")
    if producer_only and op.reused:
        raise ValueError("a reuse cannot be the producer of this receipt")
    if op.reused and op.run_id is None:
        raise ValueError("reuse requires a managed run")
    return ref


def _check_completed(session: Any, op: SaveOperation, ref: RecordRef) -> None:
    """Check the metadata link without touching payloads or repeating publication."""
    if _verified_summary(session, ref, op.input_id) is None:
        raise ValueError("completed operation lacks its result summary")
    if op.run_id is None:
        return
    run = session.get(Run, op.run_id)
    link = session.get(ResultLink, op.run_id)
    if (
        run is None
        or run.status != "succeeded"
        or run.reused is not op.reused
        or run.input_id != op.input_id
        or run.recipe_hash != ref.calculator_signature_hash
        or link is None
        or RecordRef.from_json(link.ref_json) != ref
    ):
        raise ValueError("completed operation conflicts with its run or receipt")


def _bind_alias_in(
    session: Any, input_id: int, name: str, key: str, *, create: bool, publishing: bool = False
) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("result alias must be a nonempty string")
    if not publishing:
        # A confirmed name is immutable. Do not let a later request strand an
        # interrupted producer that already has a receipt for this name.
        reserved = select(SaveOperation.signature_text).where(
            SaveOperation.input_id == input_id, SaveOperation.name == name, SaveOperation.pending_receipt()
        )
        if any(CalculatorSignature.from_json(text).hash != key for text in session.scalars(reserved)):
            raise ValueError(f"result alias {name!r} is reserved by a pending save")
    alias = session.get(ResultAlias, (input_id, name))
    if alias is None:
        if create:
            session.add(ResultAlias(input_id=input_id, name=name, calculator_hash=key))
    elif alias.calculator_hash != key:
        raise ValueError(f"result alias {name!r} already refers to a different calculator")


class _TrackedStore(SQLAlchemyResultStore):
    """Record the already-encoded receipt before the owning store commits bytes."""

    def __init__(self, engine: Any, registration: Any, *, codec: ValueCodec | None = None) -> None:
        super().__init__(engine, create=False, codec=codec)
        self._registration = registration
        self.pending: ContextVar[tuple[str, ResultRecord | None] | None] = ContextVar(
            f"save_{id(self)}", default=None
        )

    def _put(self, record: Any) -> RecordRef:
        pending = self.pending.get()
        if pending is not None:
            operation_id, parent = pending
            unchanged = parent is not None and same_measurement(parent, record)
            with self._registration() as session:
                op = session.get(SaveOperation, operation_id)
                if op is None:
                    raise ValueError("missing save operation")
                if op.name is not None:
                    _bind_alias_in(session, op.input_id, op.name, record.calculator_signature_hash, create=False)
                op.ref_json = record.ref.to_json()
                summary = json.loads(op.summary_json)
                summary["producer_operation_id"] = operation_id
                if parent is not None and unchanged and _verified_summary(session, parent.ref, op.input_id) is not None:
                    summary["copied_from"]["observations_copied"] = stage_republished_observations(
                        session, operation_id, parent.version_id
                    )
                op.summary_json = _record_summary(summary, record, self.codec)
        try:
            return super()._put(record)
        except Exception as exc:
            if pending is not None:
                # The receipt was recorded before the payload transaction. A
                # failed commit acknowledgment leaves its durability unknown.
                raise DatabasePersistenceError(record.ref, operation_id) from exc
            raise


class Database:
    """Save, browse and reuse results in SQLite or PostgreSQL.

    Parameters
    ----------
    path : path-like, str or sqlalchemy.URL
        A local SQLite file or an SQLAlchemy URL. A PostgreSQL URL without a
        driver selects psycopg 3. The target database must already exist.
    backend : SQLBackend, optional
        Override the URL dialect's policy for this instance and its adapters.
    codec : ValueCodec, optional
        Codec shared by result writes and reads. The default stores values inline.
    project : str
        Namespace for explicitly registered logical simulations.
    read_only : bool
        Open without creating tables or metadata. Enforce reads on each connection.
    journal_mode : str, optional
        Request "wal" or "delete" on writable open. Omit to keep the file's mode.
        Both modes use FULL synchronization. WAL requires local shared memory.
    wal_autocheckpoint : int, optional
        Page threshold for automatic WAL checkpoints on each connection.
        Zero disables them. Omit to keep SQLite's default.

    Returns
    -------
    Database
        A coordinator for registered inputs, results and recorded studies.
        Close it explicitly or use a context manager.

    See Also
    --------
    pynbodyext.calculate.InMemoryResultStore : Keep results in the current process.
    pynbodyext.StudyTable : Inspect detached study results.

    Notes
    -----
    A named result follows the current version. Fetch a pinned RecordRef
    to reproduce a particular version. Confirm input identity and loader
    revision before reuse. Payload writes and metadata commits are separate.
    Recovery after an interrupted association requires the receipt.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pynbodyext import Database
    >>> with TemporaryDirectory() as d:
    ...     path = Path(d) / "analysis.sqlite"
    ...     with Database(path) as db:
    ...         assert path.is_file()
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | URL,
        *,
        backend: SQLBackend | None = None,
        codec: ValueCodec | None = None,
        project: str = "default",
        read_only: bool = False,
        journal_mode: str | None = None,
        wal_autocheckpoint: int | None = None,
    ) -> None:
        if not isinstance(project, str) or not project.strip():
            raise ValueError("project must be a nonempty string")
        self.project = project
        self._closed = False
        self._read_only = read_only
        self._engine, self.path = open_database(
            path, read_only=read_only, backend=backend, journal_mode=journal_mode, wal_autocheckpoint=wal_autocheckpoint
        )
        try:
            self._backend = backend_for(self._engine)
            self._repo = AnalysisRepository(
                self._engine, allow_path_inputs=True, loaders={"default": pynbody.load}, create=False
            )
            self._store = _TrackedStore(self._engine, self._repo._registration, codec=codec)
            schemas = (OrmBase.metadata, Base.metadata, self._store.metadata)
            with self._engine.begin() as connection:
                tables = set(inspect(connection).get_table_names())
                required = {name for schema in schemas for name in schema.tables}
                missing = required - tables
                # A complete standalone ORM or result store may be attached to a new Database.
                existing = not tables.isdisjoint(Base.metadata.tables)
                partial = any(
                    not tables.isdisjoint(schema.tables) and not missing.isdisjoint(schema.tables) for schema in schemas
                )
                if missing and (read_only or existing or partial):
                    raise RuntimeError(f"incomplete database schema, missing tables: {', '.join(sorted(missing))}")
                if not read_only:
                    self._backend.prepare_database(connection, journal_mode)
                    self._backend.create_tables(connection, *schemas)
                    namespace = select(DatabaseNamespace.id).where(DatabaseNamespace.id == 1)
                    if connection.scalar(namespace) is None:
                        connection.execute(
                            self._backend.insert_once(DatabaseNamespace).values(id=1, uuid=str(uuid.uuid4()))
                        )
            self._repo._bind_store("default", self._store, database_managed=True)
        except BaseException:
            self._engine.dispose()
            raise
        self._catalogue_live: dict[int, Any] = {}
        self._particle_cache: ContextVar[ParticleCache | None] = ContextVar("particle_cache", default=None)

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("database is closed")

    @property
    def codec(self) -> ValueCodec:
        """Value codec configured for this database connection."""
        return self._store.codec

    @property
    def read_only(self) -> bool:
        """Report whether this database was opened with writes disabled."""
        return self._read_only

    def _check_write(self) -> None:
        self._check()
        if self.read_only:
            raise PermissionError("database is read-only")

    def _local_file(self) -> SQLiteFile:
        self._check()
        return SQLiteFile(self._engine, self.path)

    @property
    def journal_mode(self) -> str:
        """Effective SQLite file journal mode in lowercase."""
        return self._local_file().journal_mode

    @property
    def synchronous(self) -> str:
        """Effective SQLite synchronization level, normally FULL."""
        return self._local_file().synchronous

    @property
    def wal_autocheckpoint(self) -> int:
        """Automatic SQLite checkpoint threshold in pages."""
        return self._local_file().wal_autocheckpoint

    @property
    def wal_size_bytes(self) -> int:
        """Size of the SQLite WAL on disk, including reusable space."""
        return self._local_file().wal_size_bytes

    def checkpoint(self, mode: str = "passive") -> CheckpointResult:
        """Checkpoint a writable WAL file and return busy, log frames and copied frames."""
        self._check_write()
        return self._local_file().checkpoint(mode)

    def backup(self, destination: str | os.PathLike[str]) -> Path:
        """Back up committed state, including WAL frames, to a new standalone SQLite file.

        Return the absolute destination. The parent must exist and on POSIX must
        support hard links. The snapshot retains this database's namespace and external paths.
        A read-only source is supported. Existing destinations are never replaced.
        """
        return self._local_file().backup(Path(destination).absolute())

    @property
    def database_id(self) -> str:
        """Persistent namespace shared by byte-for-byte copies of this database."""
        self._check()
        with self._repo.session() as session:
            namespace = session.get(DatabaseNamespace, 1)
            if namespace is None:
                raise RuntimeError("database schema lacks a Study namespace")
            return namespace.uuid

    @property
    def studies(self) -> Studies:
        """Browse saved Study definitions."""
        return Studies(self, self.database_id)

    def study(self, *, objects: Any, calculations: Any) -> Study:
        """Freeze an ordered grid of exact registered inputs and calculators."""
        return Study.create(self, objects, calculations)

    def study_batches(
        self,
        *,
        objects: Iterable[Input | ObjectRef],
        calculations: Mapping[str, CalculatorBase | CalculatorSignature | str],
        batch_size: int,
        max_particles: int | None = None,
    ) -> Iterator[Study]:
        """Yield independent studies in input order with at most batch_size rows.

        The first iteration freezes the columns. Exact inputs must be unique
        within each batch. A catalogue is read one page at a time, so later
        registrations can appear in subsequent pages.

        With max_particles, start a new batch before its selected particle
        count would cross this budget. Count repeated indices each time.
        A single oversized object forms its own batch. Planning may look
        ahead one object and uses only registered membership metadata.
        """
        from .catalogues import Halos

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if max_particles is not None and (type(max_particles) is not int or max_particles < 1):
            raise ValueError("max_particles must be a positive integer")
        template = self.study(objects=(), calculations=calculations)
        if isinstance(objects, Halos):
            objects = objects._iter_handles(batch_size)
        yield from template._batches(objects, batch_size, max_particles)

    def __enter__(self) -> Database:
        """Check that the database is open and return it for use in a context manager."""
        self._check()
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the database on leaving the context, including after an exception."""
        self.close()

    def close(self) -> None:
        """Release connections; already decoded Result values remain usable."""
        self._engine.dispose()
        self._catalogue_live.clear()
        if (cache := self._particle_cache.get()) is not None:
            cache.clear()
        self._closed = True

    @contextmanager
    def particle_cache(self) -> Iterator[ParticleCache]:
        """Reuse one raw root across serial loads, each with independent working arrays.

        Keep input files and loader settings fixed until clear() or scope exit.
        Nested scopes are independent. Result reuse still follows the run mode.
        """
        self._check()
        cache = ParticleCache()
        token = self._particle_cache.set(cache)
        try:
            yield cache
        finally:
            self._particle_cache.reset(token)
            cache.clear()

    @contextmanager
    def use(self, *, mode: str = "auto") -> Any:
        """Temporarily select this database and a manual/auto/refresh policy."""
        self._check()
        if mode not in ("manual", "auto", "refresh"):
            raise ValueError("mode must be manual, auto or refresh")
        token = DATABASE_CONTEXT.set((self, mode))
        try:
            yield self
        finally:
            DATABASE_CONTEXT.reset(token)

    @staticmethod
    def _members_for(source: Input) -> Members:
        from .members import Members

        return Members(source)

    @staticmethod
    def _catalogues_for(source: Input) -> Catalogues:
        from .catalogues import Catalogues

        return Catalogues(source)

    @property
    def results(self) -> Any:
        """Search confirmed saved output recipes, contexts and member uses."""
        from .result_queries import ResultDiscovery

        return ResultDiscovery(self)

    @property
    def volumes(self) -> VisualizationDiscovery:
        """Browse Cartesian and Voronoi measurements without loading their fields."""
        return VisualizationDiscovery(self, "volume")

    @property
    def images(self) -> VisualizationDiscovery:
        """Browse scalar images and multiband products."""
        return VisualizationDiscovery(self, "image")

    @property
    def observations(self) -> VisualizationDiscovery:
        """Browse saved camera observations and named maps."""
        return VisualizationDiscovery(self, "observation")

    @property
    def snapshots(self) -> Any:
        """Browse registered root inputs, excluding derived particle selections."""
        from .objects import InputCollection

        return InputCollection(self, roots=True)

    @property
    def simulations(self) -> Any:
        """Browse simulations registered in this database by logical ID."""
        from .objects import SimulationCollection

        return SimulationCollection(self)

    @property
    def runs(self) -> list[Any]:
        """List recorded invocations ordered by start time and run ID."""
        self._check()
        return self._repo.runs()

    def bind_loader(self, name: str, loader: Any) -> None:
        """Bind trusted project code taking one local root path; rebind on reopen."""
        self._check()
        valid_name = isinstance(name, str) and bool(name.strip())
        if not valid_name or not self._repo._try_bind_loader(name, loader):
            raise ValueError("loader requires a nonempty name and callable")

    def _provider(self, sim: Any) -> Any:
        path = os.path.abspath(os.fspath(sim.ancestor.filename))
        with self._repo.session() as session:
            rows = list(session.scalars(select(DataObject).join(DataLocation).where(DataLocation.uri == path)))
        logical = [parse_input_identity(row.signature).logical for row in rows if row.timestep_id is not None]
        if len(logical) > 1:
            raise ValueError("ambiguous logical revision for path; select a database Snapshot")
        if logical:
            identity = logical[0]
            assert identity is not None
            return ConfiguredSnapshotIdentity({path: identity})
        return snapshot_identity

    def _record_input(self, desc: SavedInput) -> DataObject:
        self._check_write()
        # Close the read snapshot before rechecking a miss under the writer reservation.
        with self._repo.session() as session:
            self._backend.begin_snapshot(session.connection())
            data = self._find_recorded_input(session, desc)
            if data is not None:
                return data
        with self._repo._registration() as session:
            return self._insert_input_in(session, desc)

    def _find_recorded_input(self, session: Any, desc: SavedInput) -> DataObject | None:
        self._check_write()
        if not is_stable_sim_identity(desc.signature) or desc.location is None:
            raise ValueError("persistent results require a file-backed stable input identity")
        parsed = parse_input_identity(desc.signature)
        if parsed.root_signature != desc.root_signature:
            raise ValueError("input description conflicts with captured root")
        if desc.indices is None and parsed.kind != "snapshot":
            raise ValueError("particle selection has no exact indices")
        self._repo._check_input(parsed, desc.location)
        root_desc = replace(desc, signature=desc.root_signature, indices=None)
        data = self._repo._find_input_in(session, parsed, desc.location)
        if data is not None and self._recorded_description(session, data, root_desc, desc):
            return data
        return None

    def _record_input_in(self, session: Any, desc: SavedInput) -> DataObject:
        """Register a captured input alongside related metadata under the caller's write reservation."""
        data = self._find_recorded_input(session, desc)
        return data if data is not None else self._insert_input_in(session, desc)

    def _insert_input_in(self, session: Any, desc: SavedInput) -> DataObject:
        root = self._repo._register_input_in(session, parse_input_identity(desc.root_signature), desc.location)
        self._store_description(session, root, replace(desc, signature=desc.root_signature, indices=None))
        if desc.indices is None:
            return root
        data, _ = self._record_exact_view(session, root, desc)
        return data

    def _recorded_description(
        self, session: Any, data: DataObject, root_desc: SavedInput, desc: SavedInput
    ) -> bool:
        root = data.parent if data.parent is not None else data
        info = session.get(InputInfo, root.id)
        if info is None:
            return False
        self._check_description(session, root, root_desc, info, None)
        if desc.indices is None:
            return True
        # An ordinary save promotes a staged member. Only the writer may do that.
        if session.get(StagedMemberInput, data.id) is not None:
            return False
        info = session.get(InputInfo, data.id)
        if info is None:
            return False
        _, spec, key = self._view_descriptor(root, desc)
        selection = self._find_selection(session, data, root.id, desc.root_count, spec, key)
        if selection is None:
            return False
        self._check_description(session, data, desc, info, selection.id)
        return True

    @classmethod
    def _store_description(
        cls, session: Any, data: DataObject, desc: SavedInput, *, selection_id: int | None = None
    ) -> None:
        existing = session.get(InputInfo, data.id)
        if existing is None:
            session.add(InputInfo(input_id=data.id, description=encode_input(desc, selection_id=selection_id)))
            session.flush()
            return
        cls._check_description(session, data, desc, existing, selection_id)

    @staticmethod
    def _check_description(
        session: Any, data: DataObject, desc: SavedInput, existing: InputInfo, selection_id: int | None
    ) -> None:
        stored, selection = decode_input(existing.description, session)
        if selection is not None and selection.id != selection_id:
            raise ValueError("particle selection points to a different index block")
        # Locations can alias an input. Dataclass equality alone conflates halo IDs 1, True and 1.0.
        if replace(stored, location=desc.location) != desc or sim_identity_key(stored.signature) != data.identity_key:
            raise ValueError("input replay description changed; register a new revision")

    @staticmethod
    def _view_descriptor(root: DataObject, desc: SavedInput) -> tuple[str, SelectionSpec, str]:
        if desc.indices is None:
            raise ValueError("particle selection requires exact indices")
        parsed = parse_input_identity(desc.signature)
        kind = parsed.kind
        if kind not in ("halo", "subset") or particle_index_digest(desc.indices) != desc.signature[-1]:
            raise ValueError("particle selection digest conflicts with captured input")
        validate_particle_space(desc)
        spec = SelectionSpec.indices(list(desc.indices), family=parsed.family)
        key = descriptor_key(root.id, desc.root_count, spec, view_signature=desc.signature)
        return kind, spec, key

    @staticmethod
    def _find_selection(
        session: Any, data: DataObject, root_id: int, count: int, spec: SelectionSpec, key: str
    ) -> Selection | None:
        selection = session.scalar(select(Selection).where(Selection.descriptor_key == key))
        if selection is not None and (
            selection.root_input_id != root_id
            or selection.view_input_id != data.id
            or selection.schema != SELECTION_SCHEMA
            or selection.expected_count != count
            or selection.definition_json != spec.to_json()
        ):
            raise ValueError("selection descriptor points at a different input")
        return selection

    def _record_exact_view(
        self, session: Any, root: DataObject, desc: SavedInput, *, staged: bool = False
    ) -> tuple[DataObject, Selection]:
        kind, spec, key = self._view_descriptor(root, desc)
        previous_input_id = None
        if staged:
            previous_input_id = session.scalar(
                select(DataObject.id).where(DataObject.identity_key == sim_identity_key(desc.signature))
            )
        data = self._repo._input_row(session, root.timestep, desc.signature, kind, root)
        if staged:
            if previous_input_id is None:
                session.add(StagedMemberInput(input_id=data.id))
        else:
            session.execute(delete(StagedMemberInput).where(StagedMemberInput.input_id == data.id))
        selection = self._find_selection(session, data, root.id, desc.root_count, spec, key)
        if selection is None:
            selection = Selection(
                root_input_id=root.id, view_input_id=data.id, schema=SELECTION_SCHEMA, definition_json=spec.to_json(),
                expected_count=desc.root_count, descriptor_key=key,
            )
            session.add(selection)
            session.flush()
        self._store_description(session, data, desc, selection_id=selection.id)
        return data, selection

    def _description(self, input_id: int) -> SavedInput:
        self._check()
        with self._repo.session() as session:
            return self._description_in(session, input_id)

    def _description_in(self, session: Any, input_id: int) -> SavedInput:
        row = session.get(InputInfo, input_id)
        data = self._repo._get_input_in(session, input_id)
        if row is None or data is None:
            raise ValueError("input has no reload description")
        desc, selection = decode_input(row.description, session)
        self._repo._validate_input_metadata(data)
        parsed = parse_input_identity(desc.signature)
        validate_particle_space(desc)
        if parsed.root_signature != desc.root_signature:
            raise ValueError("invalid input replay description")
        if sim_identity_key(desc.signature) != data.identity_key:
            raise ValueError("input description conflicts with registered identity")
        if parsed.kind == "snapshot":
            if desc.indices is not None:
                raise ValueError("root input cannot contain a particle selection")
        else:
            if desc.indices is None:
                raise ValueError("invalid particle selection indices")
            if particle_index_digest(desc.indices) != desc.signature[-1]:
                raise ValueError("particle selection digest conflicts with input identity")
            if data.parent_id is None:
                raise ValueError("selection has no root input")
            root_desc = self._description_in(session, data.parent_id)
            if root_desc.root_count != desc.root_count or root_desc.signature != desc.root_signature:
                raise ValueError("selection root description conflicts with view")
            if (
                selection is None
                or selection.view_input_id != data.id
                or selection.root_input_id != data.parent_id
                or selection.expected_count != desc.root_count
            ):
                raise ValueError("input has no matching immutable Selection definition")
            self._repo._validate_selection(selection)
        return desc

    def register(
        self, sim: Any, *, simulation: str, snapshot: str, revision: str | None = None, loader: str = "default"
    ) -> Any:
        """Explicitly declare logical identity; existing path results are not rekeyed."""
        self._check()
        if sim.ancestor is not sim:
            raise ValueError("register requires a root snapshot")
        logical = LogicalSnapshotIdentity(self.project, simulation, snapshot, revision, loader)
        provider = ConfiguredSnapshotIdentity({sim.filename: logical})
        data = self._record_input(capture_input(sim, provider))
        return Input(self, data.id, _key=data.identity_key)

    def _attach(self, result: Any, desc: SavedInput, signature: CalculatorSignature) -> Any:
        result._save_input = desc
        result._save_signature = signature.to_json()
        result._database = self
        if result.from_store:
            result._source_database_id = self.database_id
        return result

    def _alias_check(self, input_id: int, name: str | None, key: str) -> None:
        if name is None:
            return
        with self._repo.session() as session:
            _bind_alias_in(session, input_id, name, key, create=False)

    def bind_alias(self, ref: RecordRef | SavedResultRef, *, name: str) -> None:
        """Name a confirmed input and recipe without appending a measurement.

        The name follows refreshes. Keep the pinned receipt to retrieve the original version.
        """
        self._check_write()
        pin = self._owned_ref(ref)
        if pin.version_id is None or pin not in self._store or self._store.pending_operation(pin) is not None:
            raise ValueError("an alias requires a confirmed pinned version")
        with self._repo._registration() as session:
            input_id = session.scalar(select(DataObject.id).where(
                DataObject.identity_key == sim_identity_key(pin.sim_signature)
            ))
            if input_id is None or _verified_summary(session, pin, input_id) is None:
                raise ValueError("an alias requires a confirmed result in this database")
            _bind_alias_in(session, input_id, name, pin.calculator_signature_hash, create=True)

    def save_result(self, result: Any, *, name: str | None = None, _run_id: str | None = None) -> RecordRef:
        """Append an immutable result version using facts captured at run time."""
        self._check_write()
        desc, text = result._save_input, result._save_signature
        if desc is None or text is None:
            raise ValueError("result has no captured input identity; run the calculator before saving")
        # Reject invalid publications before registering inputs, recipes or members.
        original = result
        result, signature = ResultRecord.validate_write(
            result, sim_signature=desc.signature, calculator_signature=CalculatorSignature.from_json(text)
        )
        text = signature.to_json()
        if not signature.stable:
            raise ValueError("persistent results require a stable calculator signature")
        summary = _value_summary(result, signature)
        parent = None
        if result.from_store and result._source_ref is not None:
            pin = result._source_ref
            if result._source_database_id == self.database_id:
                if self._store.pending_operation(pin) is not None:
                    raise ValueError("cannot publish a pending result")
                parent = self._store._require_ref(pin, signature).record
            summary["copied_from"] = {
                "database_id": result._source_database_id,
                "ref": pin.to_json(),
                "observations_copied": False,
            }
        data = self._record_input(desc)
        recipe = self._repo.register_recipe(signature)
        self._alias_check(data.id, name, recipe.hash)
        source = None if result.from_store else self._associate_catalogue(result, data.id)
        op_id = str(uuid.uuid4())
        with self._repo._registration() as session:
            session.add(
                SaveOperation(
                    id=op_id,
                    input_id=data.id,
                    signature_text=text,
                    name=name,
                    run_id=_run_id,
                    reused=False,
                    completed=False,
                    summary_json=json.dumps(summary),
                )
            )
            session.flush()
            if not result.from_store:
                stage_observations(self, session, desc, data.id, result, op_id, source=source)
        token = self._store.pending.set((op_id, parent))
        try:
            ref = self._store.store(result, sim_signature=desc.signature, calculator_signature=signature)
        except DatabasePersistenceError as exc:
            original.store_ref = exc.result_ref
            original._pending_operation = exc.operation_id
            raise
        finally:
            self._store.pending.reset(token)
        original.store_ref = ref
        original._database = self
        try:
            self._finish_save(op_id)
        except Exception as exc:
            original._pending_operation = op_id
            raise DatabasePersistenceError(ref, op_id) from exc
        return ref

    def _associate_catalogue(self, result: Any, input_id: int) -> tuple[tuple[str, ...], str | None] | None:
        if parse_input_identity(result._save_input.signature).kind != "halo":
            return None
        from .catalogues import Catalogue, associate_saved_catalogue

        link = result._save_catalogue
        catalogue = None if link is None else link[0]()
        if catalogue is not None and associate_saved_catalogue(self, catalogue, link[1], input_id):
            # A raw halo establishes its live catalogue, but the caller may have given the same adapter two names.
            matching = [pk for pk, instance in self._catalogue_live.items() if instance() is catalogue]
            if len(matching) == 1:
                number = result._save_input.signature[-2]
                halo = Catalogue(self, matching[0]).halos[number]
                return halo.object_locator, None
            return None
        with self._repo.session() as session:
            existing = session.scalar(select(ObjectSelection).where(ObjectSelection.input_id == input_id))
        if existing is None:
            import warnings

            warnings.warn(
                "Halo catalogue is unavailable or unsupported; saved as a replayable selection. "
                "Register a supported catalogue to browse it through halos.",
                UserWarning,
                stacklevel=3,
            )
        return None

    def _finish_save(
        self, operation_id: str, *, expected: RecordRef | None = None, producer_only: bool = False
    ) -> None:
        with self._repo.session() as session:
            self._backend.begin_snapshot(session.connection())
            op = session.get(SaveOperation, operation_id)
            if op is None:
                raise KeyError("unknown save operation in this database")
            ref = _operation_ref(op, expected, producer_only=producer_only)
            signature = CalculatorSignature.from_json(op.signature_text)
            # Replay validates the registered hierarchy and typed identity as well.
            description = self._description_in(session, op.input_id)
            key = signature.hash
            if self._repo._find_recipe_in(session, key, signature) is None:
                raise ValueError("saved recipe metadata conflicts with operation")
            if ref.version_id is None or ref.cache_key != RecordRef(description.signature, key).cache_key:
                raise ValueError("saved receipt conflicts with input/recipe")
            if op.completed:
                _check_completed(session, op, ref)
        if op.completed:
            if ref not in self._store:
                raise KeyError("saved payload is absent")
            return
        # finish_run validates the pinned version against the Run's store, including during recovery.
        if op.run_id is None and ref not in self._store:
            raise KeyError("saved payload is absent")
        version_id = ref.version_id

        def publish(session: Any) -> None:
            stored = session.get(SaveOperation, operation_id, with_for_update=True)
            if stored is None or any(
                getattr(stored, attr) != getattr(op, attr)
                for attr in ("input_id", "signature_text", "ref_json", "run_id", "reused", "name", "summary_json")
            ):
                raise ValueError("save operation changed before publication")
            summary = _verified_summary(session, ref, op.input_id)
            if stored.completed:
                if summary is None:
                    raise ValueError("completed operation lacks its result summary")
                return
            if summary is None:
                session.add(
                    ResultSummary(
                        version_id=version_id,
                        input_id=op.input_id,
                        calculator_hash=key,
                        ref_json=ref.to_json(),
                        summary_json=op.summary_json,
                    )
                )
            if op.name is not None:
                _bind_alias_in(session, op.input_id, op.name, key, create=True, publishing=True)
            session.flush()  # The version summary owns the foreign keys of its observations.
            if not op.reused:
                publish_observations(self, session, op.id, version_id, description.root_signature)
            from .result_queries import index_recipe

            index_recipe(session, signature)
            stored.completed = True

        if op.run_id is not None:
            self._repo.finish_run(op.run_id, ref, reused=op.reused, _publish=publish, _operation_id=op.id)
        else:
            with self._repo._registration() as session:
                publish(session)

    def recover(self, ref: RecordRef | SavedResultRef, *, operation_id: str | None = None) -> None:
        """Confirm one exact save or cache reuse.

        Supply the error's operation_id to recover a reuse.
        With only a pinned receipt, select its original producer. Never complete
        other invocations that happen to use the same version.
        """
        self._check_write()
        pin = self._owned_ref(ref)
        if pin.version_id is None:
            raise ValueError("recovery requires a pinned receipt")
        if operation_id is None:
            self._finish_save(self._producer_id(pin), expected=pin, producer_only=True)
        else:
            self._finish_save(operation_id, expected=pin)

    def _producer_id(self, pin: RecordRef) -> str:
        """Use the immutable version summary for confirmed writes, including after many hits."""
        with self._repo.session() as session:
            summary = session.get(ResultSummary, pin.version_id)
            if summary is not None:
                producer = json.loads(summary.summary_json).get("producer_operation_id")
                if isinstance(producer, str):
                    return producer
            # A pending producer and older databases have no producer pointer.
            producers = session.scalars(
                select(SaveOperation.id)
                .where(SaveOperation.reused.is_(False), SaveOperation.ref_json.in_(SaveOperation.receipt_texts(pin)))
                .limit(2)
            ).all()
            if not producers:
                raise KeyError("receipt has no registered producer in this database")
            if len(producers) != 1:
                raise ValueError("ambiguous receipt, specify the exact operation_id")
            return producers[0]

    def _owned_ref(self, ref: RecordRef | SavedResultRef) -> RecordRef:
        if isinstance(ref, SavedResultRef):
            if ref.database_id != self.database_id:
                raise ValueError("result reference belongs to another database")
            return ref.record_ref
        return ref

    def fetch(self, ref: RecordRef | SavedResultRef) -> Any:
        """Read a pinned historical version without loading particles."""
        self._check()
        scoped = isinstance(ref, SavedResultRef)
        ref = self._owned_ref(ref)
        if ref.version_id is None:
            current = self._current_refs([ref]).get(ref.cache_key)
            if current is None:
                raise KeyError(f"no stored result for {ref.key!r}")
            ref = current.confirmed_ref()
        verified = self._store._require_ref(ref)
        result = verified.to_result(self._store.codec, rebuild_calculator=not scoped)
        result._pending_operation = self._store.pending_operation(ref)
        with self._repo.session() as session:
            row = session.execute(
                select(DataObject.id, ResultSummary)
                .outerjoin(ResultSummary, ResultSummary.version_id == ref.version_id)
                .where(DataObject.identity_key == sim_identity_key(ref.sim_signature))
            ).one_or_none()
            if row is None:
                raise KeyError("receipt input is not registered in this database")
            input_id, summary = row
            if summary is not None:
                if (
                    summary.input_id != input_id
                    or summary.calculator_hash != verified.signature.hash
                    or RecordRef.from_json(summary.ref_json) != ref
                ):
                    raise ValueError("saved result summary conflicts with its receipt")
                result._save_methods = {
                    tuple(meta["output"]): meta["method"]
                    for meta in visual_outputs(json.loads(summary.summary_json))
                    if "method" in meta
                }
        if result.provenance is None or result.provenance.calculator_signature_text is None:
            raise ValueError("stored result has no calculator description")
        return self._attach(result, self._description(input_id), verified.signature)

    def describe(self, ref: RecordRef | SavedResultRef) -> dict[str, Any]:
        """Read one version's metadata, including grid axes and field units, without its payload."""
        self._check()
        ref = self._owned_ref(ref)
        if ref.version_id is None:
            raise ValueError("describe requires a pinned version reference")
        with self._repo.session() as session:
            summary = session.get(ResultSummary, ref.version_id)
            if summary is None or RecordRef.from_json(summary.ref_json) != ref:
                raise KeyError(f"no result summary for {ref.key!r}")
            return json.loads(summary.summary_json)

    def versions(self, ref: RecordRef | SavedResultRef) -> list[RecordRef]:
        """List stored versions for the referenced input and recipe after checking database ownership."""
        self._check()
        return self._store.list_versions(self._owned_ref(ref))

    def _input_id(self, key: str) -> int | None:
        with self._repo.session() as session:
            return session.scalar(select(DataObject.id).where(DataObject.identity_key == key))

    def _root_id(self, key: str) -> int:
        # Preparing a load already retrieves and validates the root's full metadata.
        pk = self._input_id(key)
        if pk is None:
            raise ValueError("input root is not registered")
        return pk

    def _registered_input(self, signature: tuple[Any, ...]) -> Any:
        key = sim_identity_key(signature)
        pk = self._input_id(key)
        return None if pk is None else Input(self, pk, _key=key)

    def _current_refs(self, addresses: Any) -> dict[str, _CurrentResult]:
        """Select current pinned addresses in one read snapshot, without decoding."""
        pending = {ref.cache_key: ref for ref in addresses}
        for ref in pending.values():
            parse_input_identity(ref.sim_signature).require_replayable()
        if not pending:
            return {}
        current, versions = self._store.pointers_table, self._store.versions_table
        found = {}
        with self._engine.connect() as connection:
            self._backend.begin_snapshot(connection)
            for keys in key_batches(connection, pending):
                rows = connection.execute(
                    select(current.c.record_key, current.c.version_id, versions.c.record_key.label("version_key"))
                    .select_from(current.outerjoin(versions, current.c.version_id == versions.c.version_id))
                    .where(current.c.record_key.in_(keys))
                )
                refs = {}
                for row in rows:
                    if row.record_key != row.version_key:
                        raise SignatureMismatchError("current cache pointer conflicts with its saved version")
                    refs[row.record_key] = replace(pending[row.record_key], version_id=row.version_id)
                receipts = {text: key for key, ref in refs.items() for text in SaveOperation.receipt_texts(ref)}
                unfinished: dict[str, str] = {}
                for texts in key_batches(connection, receipts):
                    operations = connection.execute(
                        select(SaveOperation.ref_json, SaveOperation.id).where(
                            SaveOperation.pending_receipt(),
                            SaveOperation.ref_json.in_(texts),
                        )
                    )
                    unfinished.update((receipts[row.ref_json], row.id) for row in operations)
                found.update({key: _CurrentResult(ref, unfinished.get(key)) for key, ref in refs.items()})
        return found

    def _read_version(self, ref: RecordRef, signature: CalculatorSignature) -> ResultRecord:
        return self._store._require_ref(ref, signature).record

    def _read_current(self, desc: SavedInput, signature: CalculatorSignature) -> _VerifiedRecord | None:
        address = RecordRef(desc.signature, signature.hash)
        current = self._current_refs([address]).get(address.cache_key)
        return None if current is None else self._store._require_ref(current.confirmed_ref(), signature)

    def _load(self, input_id: int, *, location_id: int | None = None) -> Any:
        desc = self._description(input_id)
        return self._load_description(desc, location_id=location_id)

    def _load_description(
        self, desc: SavedInput, *, location_id: int | None = None, for_frame: bool = False
    ) -> Any:
        parsed = parse_input_identity(desc.signature)
        parsed.require_replayable()
        root_id = self._root_id(sim_identity_key(desc.root_signature))
        cache = self._particle_cache.get()
        loaded = (
            self._repo.load_input(root_id, location_id=location_id)
            if cache is None
            else cache._load(self._repo, root_id, location_id)
        )
        if len(loaded.sim) != desc.root_count:
            if cache is not None:
                cache.clear()
            raise ValueError("loaded root particle count changed; use a new revision")
        # Selection frame replay makes its own isolated root after validation.
        if cache is not None and not for_frame:
            loaded = replace(loaded, sim=isolated_root(loaded.sim))
        if not for_frame and desc.unit_basis:
            loaded.sim.physical_units(distance=desc.unit_basis[0], velocity=desc.unit_basis[1], mass=desc.unit_basis[2])
        sim = loaded.sim
        if desc.indices is not None:
            sim = materialize_indices(loaded.sim, desc.indices, family=parsed.family)
            if parsed.kind == "halo":
                sim._halo_number = desc.signature[-2]
        if sim_identity_key(loaded.sim_identity(sim)) != sim_identity_key(desc.signature):
            raise ValueError("reloaded particle selection does not match its saved identity")
        return sim, loaded.sim_identity

    def _begin_invocation(
        self,
        session: Any,
        data: DataObject,
        desc: SavedInput,
        signature: CalculatorSignature,
        invocation: _Invocation | None,
    ) -> Any:
        """Register selected Study recipes and the current Run before any particle IO."""
        key = signature.hash
        if invocation is not None:
            for recipe_key, recipe in invocation.recipes:
                if recipe_key != key:
                    self._repo._register_recipe_in(session, recipe_key, recipe)
        # Keep the row alive in the session's weak identity map until the Run owns it.
        registered = self._repo._register_recipe_in(session, key, signature)
        root_id = data.id if data.parent_id is None else data.parent_id
        location_id = session.scalar(
            select(DataLocation.id).where(DataLocation.data_object_id == root_id, DataLocation.uri == desc.location)
        )
        selection_id = (
            None
            if desc.indices is None
            else session.scalar(
                select(Selection.id).where(
                    Selection.view_input_id == data.id,
                    Selection.definition_json == SelectionSpec.indices(
                        list(desc.indices), family=parse_input_identity(desc.signature).family
                    ).to_json(),
                )
            )
        )
        return self._repo._begin_run_in(
            session, data.id, registered.hash, store_name="default",
            input_location_id=location_id, selection_id=selection_id, database_managed=True,
        )

    def run_calculator(self, calculator: Any, source: Any, *, options: Any, mode: str) -> Any:
        """Coordinate lookup before IO, then delegate calculation to EvalEngine."""
        self._check()
        graph = calculator._validate_recipe()
        signature = calculator.to_signature()
        if mode == "auto" and not graph.can_reuse_result(options.default_record_policy):
            mode = "refresh"
        if mode != "manual":
            self._check_write()
        ready = None
        if isinstance(source, Input):
            if source._database is not self:
                raise ValueError("input belongs to another database")
            desc = source._exact_description()
        else:
            ready = source, self._provider(source)
            desc = capture_input(*ready)

        def compute() -> Any:
            return (ready if ready is not None else self._load_description(desc)), calculator, options

        return self._coordinate(desc, signature, mode, compute, source=source)

    def _start_run(
        self,
        source: Any,
        desc: SavedInput,
        signature: CalculatorSignature,
        invocation: _Invocation | None,
        record: ResultRecord | None,
        hit: Any,
    ) -> tuple[str, str | None]:
        """Commit an attempted Run together with metadata known before execution."""
        from .catalogues import Halo, _bind_object, _bind_object_in

        # A live halo can be racing another first registration. Resolve the
        # direct caller's binding before beginning its invocation as usual.
        summary = (
            _record_summary(_value_summary(hit, signature), record, self.codec) if record is not None else None
        )
        bound = None
        if isinstance(source, Halo) and invocation is None:
            bound = self._record_input(desc)
            _bind_object(self, source.object_id, bound.id)
        with self._repo._registration() as session:
            data = self._record_input_in(session, desc) if bound is None else bound
            if isinstance(source, Halo) and bound is None:
                _bind_object_in(session, source.object_id, data.id)
            run = self._begin_invocation(session, data, desc, signature, invocation)
            op_id = None
            if record is not None:
                session.flush()
                op_id = str(uuid.uuid4())
                op = SaveOperation(
                    id=op_id,
                    input_id=data.id,
                    signature_text=signature.to_json(),
                    ref_json=record.ref.to_json(),
                    run_id=run.id,
                    reused=True,
                    completed=False,
                    summary_json=summary,
                )
                session.add(op)
        return run.id, op_id

    def _coordinate(
        self,
        desc: SavedInput,
        signature: CalculatorSignature,
        mode: str,
        compute: Any,
        *,
        source: Any,
        invocation: _Invocation | None = None,
        prepare: Any = None,
    ) -> Any:
        """Share the exact same lookup, EvalEngine, ResultStore and Run lifecycle."""
        if mode != "manual" and not signature.stable:
            raise ValueError("persistent results require a stable calculator signature")
        verified = self._read_current(desc, signature) if mode == "auto" else None
        record = None if verified is None else verified.record
        hit = verified.to_result(self._store.codec, rebuild_calculator=invocation is None) if verified else None
        if verified is None and prepare is not None:
            # A cache entry may have disappeared after whole-grid preflight.
            prepare()

        # Only an already loaded caller snapshot is exactly the input captured above.
        # A loader can return a new object and must be checked after it runs.
        captured = desc if invocation is None and not isinstance(source, Input) else None
        run_id = op_id = None
        if mode != "manual":
            run_id, op_id = self._start_run(source, desc, signature, invocation, record, hit)
        if invocation is not None:
            invocation.started, invocation.run_id = True, run_id
        if record is not None:
            assert op_id is not None
            self._attach(hit, desc, signature)
            try:
                self._finish_save(op_id)
            except Exception as exc:
                raise DatabasePersistenceError(record.ref, op_id) from exc
            return hit

        try:
            (sim, provider), calculator, options = compute()
            result = execute(calculator, sim, options, provider=provider, _saved_input=captured)
        except Exception as exc:
            if run_id is None:
                raise
            self._repo.fail_run(run_id, exc, _database_managed=True)
            if invocation is not None:
                invocation.failed = True
            raise
        from .members import producer_source

        result._save_source = producer_source(source)
        if run_id is None:
            result._database = self
            return result
        self._attach(result, desc, signature)
        if result.errors:
            self._repo.fail_run(run_id, RuntimeError(str(result.errors)), _database_managed=True)
            if invocation is not None:
                invocation.failed = True
            return result
        try:
            self.save_result(result, _run_id=run_id)
        except DatabasePersistenceError:
            raise
        except Exception as exc:
            # Preserve the direct API's existing failure recording. Study
            # distinguishes a persistence failure from a scientific failure.
            if invocation is None:
                self._repo.fail_run(run_id, exc, _database_managed=True)
            raise
        return result



    def import_sublink(
        self,
        source: str | os.PathLike[str] | Mapping[str, Any],
        *,
        name: str,
        revision: str,
        root: tuple[int, int] | None = None,
        catalogues: Mapping[int, Catalogue] | None = None,
    ) -> StoredTree:
        """Save SubLink topology and optional SnapNum-to-catalogue bindings as a new version."""
        from .trees import import_sublink

        return import_sublink(self, source, name=name, revision=revision, root=root, catalogues=catalogues)

    def tree(self, name: str, *, revision: str) -> StoredTree:
        """Open an exact tree revision without consulting the HDF5 or particle files."""
        from .trees import load_tree

        return load_tree(self, name, revision)

    def register_catalogue(self, snap: Any, catalogue: Any, *, name: str, revision: str | None = None) -> Any:
        """Register a named HaloNumberCatalogue and its optional revision on a root snapshot."""
        from .catalogues import register_catalogue

        self._check_write()

        return register_catalogue(self, snap, catalogue, name=name, revision=revision)

    def set_default_catalogue(self, snap: Any, name: str) -> None:
        """Save the named catalogue as the snapshot's default for halo and subhalo lookups."""
        self._check_write()
        if snap._database is not self:
            raise ValueError("snapshot belongs to another database")
        catalogue = snap.catalogues[name]
        with self._repo.session() as session, session.begin():
            info = session.get(InputInfo, snap.input_id)
            if info is None:
                raise ValueError("snapshot has no reload description")
            info.default_catalogue_id = catalogue.catalogue_id
