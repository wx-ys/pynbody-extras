"""Metadata transactions around an existing calculator and independent result store.

A running row is committed before execution. Only the last metadata transaction
changes it to succeeded and inserts a pinned result link. Payload writes are not
part of that transaction; explicit recovery never guesses which version belongs
here. Query methods return the immediate run chain loaded; use session() for
collection navigation and arbitrary SQLAlchemy queries.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable  # noqa: TC003 - runtime finish_run annotations
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, insert, or_, select, update
from sqlalchemy.engine import URL, Engine  # noqa: TC002 - runtime repository constructor annotations
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Load, Session, contains_eager, joinedload, sessionmaker

from pynbodyext.calculate.result.signature import CalculatorSignature
from pynbodyext.calculate.runtime.sim_identity import _effective_identity, _is_file_name, _pinned_provider
from pynbodyext.calculate.store import RESULT_STORE_SCHEMA, RecordRef, ResultStore
from pynbodyext.calculate.store.identity import sim_identity_key
from pynbodyext.sql import SQLAlchemyResultStore, backend_for
from pynbodyext.sql.backends import standalone_engine
from pynbodyext.sql.publication import has_save_operations, save_operations

from .catalogues import CatalogueObjectKey, catalogue_identity_key, typed_object_key, validate_kind
from .environment import execution_context_json, validate_execution_metadata
from .loading import LoadedInput, SnapshotLoader, load_snapshot, parse_input_identity, validate_local_location
from .models import (
    Base,
    Catalogue,
    CatalogueObject,
    DataLocation,
    DataObject,
    Recipe,
    ResultLink,
    Run,
    Selection,
    Simulation,
    Timestep,
)
from .records import AssociationIssue, RecordedRun, RunExecutionError, RunPersistenceError
from .selections import SELECTION_SCHEMA, SelectionSpec, descriptor_key

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from pynbodyext.calculate.nodes.base import CalculatorBase
    from pynbodyext.calculate.result.result import Result
    from pynbodyext.calculate.runtime.logical_identity import LogicalSnapshotIdentity
    from pynbodyext.calculate.runtime.options import RunOptions
    from pynbodyext.calculate.runtime.sim_identity import SimIdentityProvider

    from .loading import InputIdentity


def _nonempty(value: str, name: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_independent_run(session: Session, run: Run) -> None:
    """Legacy managed runs predate the invocation marker but still own a journal entry."""
    if run.execution_context.get("managed_by") == "database" or (
        has_save_operations(session.connection())
        and session.scalar(select(save_operations.c.id).where(save_operations.c.run_id == run.id).limit(1)) is not None
    ):
        raise ValueError("a Database-managed run must be finalized through Database")


def _check_operation(session: Session, run: Run, operation_id: str, ref: RecordRef, reused: bool | None) -> None:
    """Recheck the exact claim under the same writer as the status change and publication."""
    op = session.execute(select(save_operations).where(save_operations.c.id == operation_id)).one_or_none()
    if (
        op is None
        or op.run_id != run.id
        or op.input_id != run.input_id
        or op.reused is not reused
        or op.ref_json is None
        or RecordRef.from_json(op.ref_json) != ref
        or not CalculatorSignature.from_json(op.signature_text).same_identity(
            CalculatorSignature.from_json(run.recipe.signature_text)
        )
    ):
        raise ValueError("save operation conflicts with the managed run, receipt or reuse status")


def _input_relations(*, locations: bool = False) -> tuple[Load, ...]:
    """Load the identity hierarchy. Detached inputs and selections also need locations."""
    load = Load(DataObject)
    hierarchy = (
        load.joinedload(DataObject.timestep).joinedload(Timestep.simulation),
        load.joinedload(DataObject.parent),
    )
    if locations:
        return (*hierarchy, load.selectinload(DataObject.locations))
    return hierarchy


def _run_query() -> Any:
    return select(Run).options(
        joinedload(Run.input).options(*_input_relations()),
        joinedload(Run.input_location),
        joinedload(Run.recipe),
        joinedload(Run.result_link),
        joinedload(Run.selection).options(*_selection_relations()),
    )


def _selection_relations() -> tuple[Load, ...]:
    load = Load(Selection)
    relations = _input_relations(locations=True)
    return (
        load.joinedload(Selection.root_input).options(*relations),
        load.joinedload(Selection.view_input).options(*relations),
    )


def _catalogue_query() -> Any:
    return select(Catalogue).options(joinedload(Catalogue.root_input).options(*_input_relations()))


def _catalogue_object_query() -> Any:
    return select(CatalogueObject).options(
        joinedload(CatalogueObject.catalogue).joinedload(Catalogue.root_input).options(*_input_relations()),
        joinedload(CatalogueObject.host),
    )


class AnalysisRepository:
    """Relate scientific objects, recipes, runs and named-store result references.

    SQLite and PostgreSQL share the same metadata model. Store and loader bindings are copied and kept
    in process; reopen with equivalent bindings. Loader callables accept one local
    absolute path/prefix and return a root SimSnap; pre-bind options in project
    code. No implicit loader, serialized callable or credentials stored in SQL.
    Explicitly importing this package requires the existing ``store`` extra.

    Parameters
    ----------
    url_or_engine : str, URL or Engine
        SQLAlchemy metadata location or an existing engine.
    stores : mapping, optional
        Named result stores used to save and retrieve pinned versions.
    loaders : mapping, optional
        Registered loader names mapped to local callables.
    create : bool, optional
        Initialize missing repository tables by default. Disable when using an existing
        schema.
    allow_path_inputs : bool, optional
        Opt in to identities based on local paths.

    Returns
    -------
    AnalysisRepository
        Metadata entry point for input registration, recorded execution and association
        audits.

    See Also
    --------
    run_study : Execute a grid of registered roots and calculations.
    RunPersistenceError : Inspect interrupted metadata commits.

    Notes
    -----
    The running row commits before the calculation. Result payloads and metadata commit
    separately. Keep the engine alive throughout use and dispose an engine you own when
    finished.

    Examples
    --------
    >>> from pynbodyext.orm import AnalysisRepository
    >>> repo = AnalysisRepository("sqlite://")
    >>> assert repo.runs() == [] and repo.audit() == []
    >>> repo.engine.dispose()
    """

    def __init__(
        self,
        url_or_engine: str | URL | Engine,
        *,
        stores: Mapping[str, ResultStore] | None = None,
        loaders: Mapping[str, SnapshotLoader] | None = None,
        create: bool = True,
        allow_path_inputs: bool = False,
    ) -> None:
        self.allow_path_inputs = allow_path_inputs
        self.engine = standalone_engine(url_or_engine)
        self._backend = backend_for(self.engine)
        self._backend.configure_repository(self.engine)
        self._stores: dict[str, ResultStore] = {}
        self._managed_store: ResultStore | None = None
        for name, store in dict(stores or {}).items():
            self._bind_store(name, store)
        self._loaders: dict[str, SnapshotLoader] = {}
        for name, loader in dict(loaders or {}).items():
            _nonempty(name, "loader_id")
            if not self._try_bind_loader(name, loader):
                raise TypeError("loader bindings must be callable")
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)
        if create:
            with self.engine.begin() as connection:
                self._backend.create_tables(connection, Base.metadata)

    def session(self) -> Session:
        """Open a caller-owned session; use a context manager and explicit commit."""
        return self._sessions()

    @contextmanager
    def _registration(self) -> Iterator[Session]:
        """Make a first registration and verification of existing keys one atomic decision."""
        with self.session() as session, session.begin():
            self._backend.begin_registration(session.connection())
            yield session

    def _bind_store(self, name: str, store: ResultStore, *, database_managed: bool = False) -> None:
        """Database installs its tracked store after the session factory exists."""
        _nonempty(name, "store_name")
        if not isinstance(store, ResultStore):
            raise TypeError("store bindings must implement ResultStore")
        self._stores[name] = store
        if database_managed:
            self._managed_store = store

    def _try_bind_loader(self, name: str, loader: object) -> bool:
        """Leave the prior binding intact for non-callables. Each API owns its name and error policy."""
        if not callable(loader):
            return False
        self._loaders[name] = loader
        return True

    def _store(self, name: str) -> ResultStore:
        _nonempty(name, "store_name")
        if name not in self._stores:
            raise KeyError(f"result store {name!r} is not bound")
        return self._stores[name]

    def register_input(
        self, identity: LogicalSnapshotIdentity | tuple[Any, ...], *, location: str | None = None
    ) -> DataObject:
        """Register a root/view; path identities require allow_path_inputs=True."""
        parsed = parse_input_identity(identity)
        self._check_input(parsed, location)
        with self.session() as session:
            data = self._find_input_in(session, parsed, location)
            if data is not None:
                return data
        with self._registration() as session:
            return self._register_input_in(session, parsed, location)

    def _check_input(self, parsed: InputIdentity, location: str | None) -> None:
        if parsed.logical is None and not self.allow_path_inputs:
            raise ValueError("ORM inputs require a configured logical snapshot identity unless allow_path_inputs=True")
        if location is not None:
            _nonempty(location, "location")

    def _find_input_in(self, session: Session, parsed: InputIdentity, location: str | None) -> DataObject | None:
        """Validate the entire registration in one snapshot without reserving the writer."""
        query = select(DataObject).where(DataObject.identity_key == sim_identity_key(parsed.signature))
        if location is not None:
            owner = DataObject.id if parsed.kind == "snapshot" else DataObject.parent_id
            query = query.join(DataLocation, DataLocation.data_object_id == owner).where(DataLocation.uri == location)
        data = session.scalar(query.options(*_input_relations()))
        if data is not None:
            self._validate_input_metadata(data)
        return data

    def _register_input_in(self, session: Session, parsed: InputIdentity, location: str | None) -> DataObject:
        """Recheck all keys under the caller's write reservation before inserting."""
        signature, logical, kind = parsed.signature, parsed.logical, parsed.kind
        timestep = None
        if logical is not None:
            simulation = session.scalar(
                select(Simulation).where(
                    Simulation.project_id == logical.project_id, Simulation.logical_id == logical.simulation_id
                )
            )
            if simulation is None:
                simulation = Simulation(project_id=logical.project_id, logical_id=logical.simulation_id)
                session.add(simulation)
                session.flush()
            timestep = session.scalar(
                select(Timestep).where(
                    Timestep.simulation_id == simulation.id, Timestep.logical_id == logical.timestep_id
                )
            )
            if timestep is None:
                timestep = Timestep(simulation=simulation, logical_id=logical.timestep_id)
                session.add(timestep)
                session.flush()
        root_sig = parsed.root_signature
        root = self._input_row(session, timestep, root_sig, "snapshot")
        data = root if kind == "snapshot" else self._input_row(session, timestep, signature, kind, root)
        if (
            location is not None
            and session.scalar(
                select(DataLocation.id).where(DataLocation.data_object_id == root.id, DataLocation.uri == location)
            )
            is None
        ):
            session.add(DataLocation(data_object=root, uri=location))
        return data

    @staticmethod
    def _input_row(
        session: Session, timestep: Timestep | None, signature: tuple[Any, ...], kind: str, parent: DataObject | None = None
    ) -> DataObject:
        key = sim_identity_key(signature)
        data = session.scalar(select(DataObject).where(DataObject.identity_key == key))
        if data is None:
            data = DataObject(
                timestep=timestep, identity_key=key, identity_json=json.dumps(signature), kind=kind, parent=parent
            )
            session.add(data)
            session.flush()
        elif (
            sim_identity_key(data.signature) != key
            or data.timestep_id != (None if timestep is None else timestep.id)
            or data.kind != kind
            or data.parent_id != (None if parent is None else parent.id)
        ):
            raise ValueError("stored input metadata conflicts with its identity")
        return data

    def register_recipe(self, signature: CalculatorSignature) -> Recipe:
        """Register the existing stable DAG signature, not an alternative executor."""
        key = signature.hash
        with self.session() as session:
            if (recipe := self._find_recipe_in(session, key, signature)) is not None:
                return recipe
        with self._registration() as session:
            return self._register_recipe_in(session, key, signature)

    @staticmethod
    def _find_recipe_in(session: Session, key: str, signature: CalculatorSignature) -> Recipe | None:
        """Match the complete stored recipe in the caller's current transaction."""
        if not signature.stable:
            raise ValueError("ORM recipes must have a stable CalculatorSignature")
        recipe = session.get(Recipe, key)
        if recipe is not None and not CalculatorSignature.from_json(recipe.signature_text).same_identity(signature):
            raise ValueError("stored recipe conflicts with its hash")
        return recipe

    def _register_recipe_in(self, session: Session, key: str, signature: CalculatorSignature) -> Recipe:
        """Recheck and register a recipe inside a reserved metadata transaction."""
        recipe = self._find_recipe_in(session, key, signature)
        if recipe is None:
            text = signature.to_json()
            if CalculatorSignature.from_json(text).hash != key:
                raise ValueError("recipe changed during registration")
            recipe = Recipe(hash=key, signature_text=text)
            session.add(recipe)
        return recipe

    @staticmethod
    def _get_input_in(session: Session, input_id: int) -> DataObject | None:
        """Read the input hierarchy in the caller's session without fetching locations."""
        return session.get(DataObject, input_id, options=_input_relations())

    def get_input(self, input_id: int) -> DataObject:
        """Return detached input metadata with hierarchy, parent and locations loaded."""
        with self.session() as session:
            data = session.scalar(
                select(DataObject)
                .where(DataObject.id == input_id)
                .options(*_input_relations(locations=True))
            )
            if data is None:
                raise KeyError(f"unknown input {input_id!r}")
            return data

    @staticmethod
    def _validate_catalogue(catalogue: Catalogue) -> None:
        root = catalogue.root_input
        signature = AnalysisRepository._validate_input_metadata(root).signature
        if root.kind != "snapshot":
            raise ValueError("catalogue root must be a registered root snapshot")
        key = catalogue_identity_key(
            signature, catalogue.catalogue_id, catalogue.finder, catalogue.revision, catalogue.loader_id
        )
        if catalogue.identity_key != key:
            raise ValueError("stored catalogue metadata conflicts with its identity")

    @staticmethod
    def _validate_catalogue_object(data: CatalogueObject) -> None:
        AnalysisRepository._validate_catalogue(data.catalogue)
        validate_kind(data.kind)
        if data.host_id is not None:
            host = data.host
            if data.kind != "subhalo" or host is None or host.kind != "halo" or host.catalogue_fk != data.catalogue_fk:
                raise ValueError("subhalo host must be a halo in the same catalogue")

    def register_catalogue(
        self,
        root_input_id: int,
        catalogue_id: str,
        *,
        finder: str,
        revision: str | None = None,
        loader_id: str = "default",
    ) -> Catalogue:
        """Idempotently register metadata for a validated root, without loading it.

        Scientific identity includes the root logical signature and all labels.
        An absent revision is part of this identity, not a SQL wildcard.
        """
        with self._registration() as session:
            row = self._register_catalogue_in(
                session, root_input_id, catalogue_id, finder=finder, revision=revision, loader_id=loader_id
            )
        return self.get_catalogue(row.id)

    def _register_catalogue_in(
        self,
        session: Session,
        root_input_id: int,
        catalogue_id: str,
        *,
        finder: str,
        revision: str | None,
        loader_id: str = "default",
    ) -> Catalogue:
        root = self._get_input_in(session, root_input_id)
        if root is None:
            raise KeyError(f"unknown input {root_input_id!r}")
        signature = self._validate_input_metadata(root).signature
        if root.kind != "snapshot":
            raise ValueError("catalogue root must be a registered root snapshot")
        key = catalogue_identity_key(signature, catalogue_id, finder, revision, loader_id)
        data = session.scalar(
            _catalogue_query().where(
                or_(
                    Catalogue.identity_key == key,
                    and_(
                        Catalogue.root_input_id == root_input_id,
                        Catalogue.catalogue_id == catalogue_id,
                        Catalogue.finder == finder,
                        Catalogue.revision == revision,
                        Catalogue.loader_id == loader_id,
                    ),
                )
            )
        )
        if data is None:
            data = Catalogue(
                root_input=root,
                identity_key=key,
                catalogue_id=catalogue_id,
                finder=finder,
                revision=revision,
                loader_id=loader_id,
            )
            session.add(data)
            session.flush()
        else:
            self._validate_catalogue(data)
            if data.root_input_id != root_input_id:
                raise ValueError("stored catalogue root conflicts with its identity")
        return data

    @staticmethod
    def _register_halos_in(session: Session, catalogue_pk: int, keys: list[str]) -> IntegrityError | None:
        """Insert an adapter's unique, ordered halo keys under its writer reservation.

        If a row is rejected the caller commits the previously accepted prefix
        before raising the returned error, so a retry can resume in place.
        """
        known = set()
        for key, host in session.execute(
            select(CatalogueObject.typed_object_key, CatalogueObject.host_id).where(
                CatalogueObject.catalogue_fk == catalogue_pk, CatalogueObject.kind == "halo"
            )
        ):
            if host is not None:
                raise ValueError("subhalo host must be a halo in the same catalogue")
            known.add(key)
        statement = insert(CatalogueObject)
        for start in range(0, len(keys), 500):
            rows = [
                {"catalogue_fk": catalogue_pk, "kind": "halo", "typed_object_key": key}
                for key in keys[start : start + 500]
                if key not in known
            ]
            if not rows:
                continue
            try:
                with session.begin_nested():
                    session.execute(statement, rows)
            except IntegrityError:
                # Only replay a failed page. A per-row savepoint also undoes
                # a trigger that rejects the row *after* SQLite inserted it.
                for row in rows:
                    try:
                        with session.begin_nested():
                            session.execute(statement, row)
                    except IntegrityError as exc:
                        return exc
                raise
        return None

    def get_catalogue(self, catalogue_pk: int) -> Catalogue:
        """Return detached metadata with root, parent and timestep/simulation loaded."""
        with self.session() as session:
            data = session.scalar(_catalogue_query().where(Catalogue.id == catalogue_pk))
            if data is None:
                raise KeyError(f"unknown catalogue {catalogue_pk!r}")
            self._validate_catalogue(data)
            return data

    def catalogues(self, root_input_id: int) -> list[Catalogue]:
        """List catalogues for a root by primary key, with get_catalogue relations."""
        with self.session() as session:
            rows = list(
                session.scalars(
                    _catalogue_query().where(Catalogue.root_input_id == root_input_id).order_by(Catalogue.id)
                )
            )
            for data in rows:
                self._validate_catalogue(data)
            return rows

    def register_catalogue_object(
        self, catalogue_pk: int, object_key: CatalogueObjectKey, *, kind: str = "halo", host_id: int | None = None
    ) -> CatalogueObject:
        """Register a typed object key; conflicting host metadata never reparents.

        Only subhalos can have hosts, and a supplied host must be a halo in the
        same catalogue. A subhalo without a known host is valid.
        """
        validate_kind(kind)
        key = typed_object_key(object_key)
        with self._registration() as session:
            row = self._register_catalogue_object_in(session, catalogue_pk, key, kind=kind, host_id=host_id)
        return self.get_catalogue_object(row.id)

    def _register_catalogue_object_in(
        self, session: Session, catalogue_pk: int, key: str, *, kind: str, host_id: int | None
    ) -> CatalogueObject:
        # Keep the catalogue even on a first registration. Its hierarchy is
        # shared with the existing object only within this write transaction.
        stmt = (
            _catalogue_query()
            .add_columns(CatalogueObject)
            .outerjoin(Catalogue.objects.and_(CatalogueObject.kind == kind, CatalogueObject.typed_object_key == key))
            .options(contains_eager(CatalogueObject.catalogue))
            .where(Catalogue.id == catalogue_pk)
        )
        if kind == "subhalo":
            stmt = stmt.options(joinedload(CatalogueObject.host))
        pair = session.execute(stmt).one_or_none()
        if pair is None:
            raise KeyError(f"unknown catalogue {catalogue_pk!r}")
        catalogue, data = pair
        self._validate_catalogue(catalogue)
        if host_id is not None:
            host = session.get(CatalogueObject, host_id)
            if host is None:
                raise KeyError(f"unknown catalogue host {host_id!r}")
            if kind != "subhalo" or host.kind != "halo" or host.catalogue_fk != catalogue_pk:
                raise ValueError("subhalo host must be a halo in the same catalogue")
        if data is None:
            data = CatalogueObject(catalogue_fk=catalogue_pk, kind=kind, typed_object_key=key, host_id=host_id)
            session.add(data)
            session.flush()
        else:
            self._validate_catalogue_object(data)
            if data.host_id != host_id:
                raise ValueError("stored catalogue object conflicts with requested host")
        return data

    def get_catalogue_object(self, object_pk: int) -> CatalogueObject:
        """Return detached object with catalogue/root hierarchy and scalar host loaded."""
        with self.session() as session:
            data = session.scalar(_catalogue_object_query().where(CatalogueObject.id == object_pk))
            if data is None:
                raise KeyError(f"unknown catalogue object {object_pk!r}")
            self._validate_catalogue_object(data)
            return data

    def catalogue_objects(
        self,
        catalogue_pk: int,
        *,
        kind: str | None = None,
        host_id: int | None = None,
        object_key: CatalogueObjectKey | None = None,
        after_id: int | None = None,
        limit: int | None = None,
    ) -> list[CatalogueObject]:
        """List validated objects in primary key order, optionally after a previous page.

        Pass the last row's primary key as `after_id`. A missing filter or limit
        leaves that aspect unrestricted. Immediate relations match get_catalogue_object.
        Collection navigation and unhosted-only queries use a caller-owned session.
        """
        stmt = (
            _catalogue_object_query().where(CatalogueObject.catalogue_fk == catalogue_pk).order_by(CatalogueObject.id)
        )
        if kind is not None:
            validate_kind(kind)
            stmt = stmt.where(CatalogueObject.kind == kind)
        if host_id is not None:
            stmt = stmt.where(CatalogueObject.host_id == host_id)
        if object_key is not None:
            stmt = stmt.where(CatalogueObject.typed_object_key == typed_object_key(object_key))
        if after_id is not None:
            if type(after_id) is not int:
                raise ValueError("after_id must be an integer")
            stmt = stmt.where(CatalogueObject.id > after_id)
        if limit is not None:
            if type(limit) is not int or limit < 0:
                raise ValueError("limit must be a nonnegative integer")
            stmt = stmt.limit(limit)
        with self.session() as session:
            rows = list(session.scalars(stmt))
            for data in rows:
                self._validate_catalogue_object(data)
            return rows

    @staticmethod
    def _validate_selection(selection: Selection) -> SelectionSpec:
        root = selection.root_input
        view = selection.view_input
        root_identity = AnalysisRepository._validate_input_metadata(root)
        view_identity = AnalysisRepository._validate_input_metadata(view)
        if (
            root.kind != "snapshot"
            or root.id != selection.root_input_id
            or view.id != selection.view_input_id
            or view.kind not in ("subset", "halo")
            or view.parent_id != root.id
            or sim_identity_key(view_identity.root_signature) != sim_identity_key(root_identity.signature)
        ):
            raise ValueError("selection root/view metadata is inconsistent")
        if selection.schema != SELECTION_SCHEMA:
            raise ValueError("unsupported selection schema")
        spec = SelectionSpec.from_json(selection.definition_json)
        if (
            spec.to_json() != selection.definition_json
            or descriptor_key(
                root.id,
                selection.expected_count,
                spec,
                view_signature=view_identity.signature,
            )
            != selection.descriptor_key
        ):
            raise ValueError("selection descriptor conflicts with its definition or root particle count")
        return spec

    def _read_selection(self, selection_id: int) -> tuple[Selection, SelectionSpec]:
        """Keep the validated spec with its row for this read only."""
        query = select(Selection).options(*_selection_relations()).where(Selection.id == selection_id)
        with self.session() as session:
            selection = session.scalar(query)
            if selection is None:
                raise KeyError(f"unknown selection {selection_id!r}")
            return selection, self._validate_selection(selection)

    def get_selection(self, selection_id: int) -> Selection:
        """Return a validated detached definition with root/view hierarchy loaded."""
        selection, _ = self._read_selection(selection_id)
        return selection

    def _validate_loaded_root(self, loaded: LoadedInput) -> DataObject:
        from pynbody.snapshot import SimSnap

        from pynbodyext.calculate.runtime.logical_identity import ConfiguredSnapshotIdentity
        from pynbodyext.calculate.runtime.sim_identity import snapshot_identity

        if not isinstance(loaded, LoadedInput):
            raise TypeError("selection registration requires a LoadedInput root")
        root = self.get_input(loaded.input.id)
        signature = self._validate_input_metadata(root).signature
        supplied = self._validate_input_metadata(loaded.input).signature
        if root.kind != "snapshot" or sim_identity_key(supplied) != sim_identity_key(signature):
            raise ValueError("selection requires matching registered root metadata")
        location = next((item for item in root.locations if item.id == loaded.location.id), None)
        if location is None or loaded.location.data_object_id != root.id or location.uri != loaded.location.uri:
            raise ValueError("selection loaded location does not belong to registered root")
        validate_local_location(location.uri)
        sim = loaded.sim
        if not isinstance(sim, SimSnap) or sim.ancestor is not sim:
            raise ValueError("selection registration requires a root snapshot, not a view")
        validate_local_location(os.fspath(sim.filename))
        if (
            not (isinstance(loaded.sim_identity, ConfiguredSnapshotIdentity) or loaded.sim_identity is snapshot_identity)
            or getattr(sim, "_transformations", None)
            or sim_identity_key(loaded.sim_identity(sim)) != sim_identity_key(signature)
        ):
            raise ValueError("selection root has an external transformation or mismatched provider identity")
        return root

    def register_selection(self, loaded_root: LoadedInput, spec: SelectionSpec) -> Selection:
        """Materialize once, then atomically register the definition and view.

        expected_count is derived from this untransformed root. Multiple
        definitions can share a DataObject without overwriting one another.
        """
        root = self._validate_loaded_root(loaded_root)
        if not isinstance(spec, SelectionSpec):
            raise TypeError("selection requires a SelectionSpec")
        expected_count = len(loaded_root.sim)
        view_sim = spec.materialize(loaded_root)
        self._validate_loaded_root(loaded_root)
        parsed = parse_input_identity(loaded_root.sim_identity(view_sim))
        signature, kind = parsed.signature, parsed.kind
        if kind != "subset" or sim_identity_key(parsed.root_signature) != root.identity_key:
            raise ValueError("materialized selection has an invalid view identity")
        key = descriptor_key(root.id, expected_count, spec, view_signature=signature)
        with self._registration() as session:
            fresh_root = self._get_input_in(session, root.id)
            if fresh_root is None or self._validate_input_metadata(fresh_root).signature != root.signature:
                raise ValueError("selection root changed during registration")
            location = session.get(DataLocation, loaded_root.location.id)
            if location is None or location.data_object_id != root.id or location.uri != loaded_root.location.uri:
                raise ValueError("selection root location changed during registration")
            view = self._input_row(session, fresh_root.timestep, signature, kind, fresh_root)
            selection = session.scalar(select(Selection).where(Selection.descriptor_key == key))
            if selection is None:
                selection = Selection(
                    root_input=fresh_root,
                    view_input=view,
                    schema=SELECTION_SCHEMA,
                    definition_json=spec.to_json(),
                    expected_count=expected_count,
                    descriptor_key=key,
                )
                session.add(selection)
                session.flush()
            else:
                self._validate_selection(selection)
                if (
                    selection.view_input_id != view.id
                    or selection.root_input_id != root.id
                    or selection.expected_count != expected_count
                    or selection.definition_json != spec.to_json()
                ):
                    raise ValueError("existing selection descriptor conflicts with materialized view")
            selection_id = selection.id
        return self.get_selection(selection_id)

    @staticmethod
    def _replay_selection(selection: Selection, spec: SelectionSpec, loaded: LoadedInput) -> LoadedInput:
        if sim_identity_key(loaded.sim_identity(loaded.sim)) != selection.root_input.identity_key:
            raise ValueError("loaded root identity/revision conflicts with selection")
        if len(loaded.sim) != selection.expected_count:
            raise ValueError("loaded root particle count differs from selection expected_count")
        parsed = parse_input_identity(selection.view_input.signature)
        parsed.require_replayable()
        view = spec.materialize(loaded)
        if parsed.kind == "halo":
            view._halo_number = parsed.signature[-2]
        if (
            sim_identity_key(loaded.sim_identity(loaded.sim)) != selection.root_input.identity_key
            or sim_identity_key(loaded.sim_identity(view)) != selection.view_input.identity_key
        ):
            raise ValueError("materialized selection identity/digest differs from registered view")
        return LoadedInput(view, selection.view_input, loaded.location, loaded.sim_identity)

    def load_selection(self, selection_id: int, *, location_id: int | None = None) -> LoadedInput:
        """Load the selected root location and replay one validated definition.

        Count and index digest cannot detect arbitrary same-count data edits;
        callers maintain revisions or explicitly refresh affected calculations.
        """
        selection, spec = self._read_selection(selection_id)
        request = self._prepare_load(selection.root_input_id, location_id)
        return self._replay_selection(selection, spec, load_snapshot(*request))

    def run_selection(
        self,
        calculator: CalculatorBase,
        selection_id: int,
        *,
        store_name: str,
        location_id: int | None = None,
        reuse: bool = True,
        options: RunOptions | None = None,
        execution_metadata: Mapping[str, Any] | None = None,
    ) -> RecordedRun:
        """Commit a view Run before root loading/replay, then use the existing DAG.

        Selected URI is the root source; input and pinned receipt identify the
        view. Replay also runs before cache reuse. Errors follow run_input.
        """
        metadata = validate_execution_metadata(execution_metadata)
        backend = self._store(store_name)
        selection, spec = self._read_selection(selection_id)
        request = self._prepare_load(selection.root_input_id, location_id)
        recipe = self.register_recipe(calculator._checked_signature())
        run = self.begin_run(
            selection.view_input_id,
            recipe.hash,
            store_name=store_name,
            input_location_id=request[1].id,
            selection_id=selection.id,
            execution_metadata=metadata,
        )

        def execute() -> Result:
            loaded = self._replay_selection(selection, spec, load_snapshot(*request))
            return calculator.run(
                loaded.sim, store=backend, sim_identity=loaded.sim_identity, reuse=reuse, options=options
            )

        return self._execute_run(run, execute)

    def _prepare_load(
        self, input_id: int, location_id: int | None
    ) -> tuple[DataObject, DataLocation, LogicalSnapshotIdentity | None, SnapshotLoader]:
        data = self.get_input(input_id)
        parsed = self._validate_input_metadata(data)
        if parsed.kind != "snapshot":
            raise ValueError("only registered root snapshots can be loaded; view selection is not reconstructible")
        if parsed.loader_id not in self._loaders:
            raise KeyError(f"snapshot loader {parsed.loader_id!r} is not bound")
        location: DataLocation | None
        if location_id is None:
            if len(data.locations) != 1:
                raise ValueError("input needs exactly one location, or an explicit location_id")
            location = data.locations[0]
        else:
            location = next((item for item in data.locations if item.id == location_id), None)
            if location is None:
                raise ValueError("selected location does not belong to input")
        validate_local_location(location.uri)
        return data, location, parsed.logical, self._loaders[parsed.loader_id]

    def load_input(self, input_id: int, *, location_id: int | None = None) -> LoadedInput:
        """Load a registered root using its loader_id binding, without creating a Run.

        One location is selected automatically; with multiple locations pass its
        database ``location_id`` explicitly. Local absolute paths/prefixes only.
        Errors propagate; no alternate location, retry or live-snapshot cache.
        """
        return load_snapshot(*self._prepare_load(input_id, location_id))

    def run_input(
        self,
        calculator: CalculatorBase,
        input_id: int,
        *,
        store_name: str,
        location_id: int | None = None,
        reuse: bool = True,
        options: RunOptions | None = None,
        execution_metadata: Mapping[str, Any] | None = None,
    ) -> RecordedRun:
        """Commit a Run, load a selected registered root, then execute the calculator.

        Invalid requests fail preflight. Loading/validation failures after Run
        creation are recorded like calculation errors. Even cache hits load the
        snapshot; result refresh and explicit recovery follow ``run`` semantics.
        ``execution_metadata`` records tool_versions/random_seed without seeding
        RNGs or changing keys; context describes this invocation, not its payload.
        """
        metadata = validate_execution_metadata(execution_metadata)
        backend = self._store(store_name)
        request = self._prepare_load(input_id, location_id)
        recipe = self.register_recipe(calculator._checked_signature())
        run = self.begin_run(
            input_id, recipe.hash, store_name=store_name, input_location_id=request[1].id, execution_metadata=metadata
        )

        def execute() -> Result:
            loaded = load_snapshot(*request)
            return calculator.run(
                loaded.sim, store=backend, sim_identity=loaded.sim_identity, reuse=reuse, options=options
            )

        return self._execute_run(run, execute)

    def begin_run(
        self,
        input_id: int,
        recipe_hash: str,
        *,
        store_name: str,
        input_location_id: int | None = None,
        selection_id: int | None = None,
        execution_metadata: Mapping[str, Any] | None = None,
    ) -> Run:
        """Commit running and its context before work starts.

        Unknown inputs/recipes/stores and invalid execution_metadata fail before
        creating a Run. Without an explicit location the context URI is null.
        """
        with self.session() as session, session.begin():
            return self._begin_run_in(
                session, input_id, recipe_hash, store_name=store_name, input_location_id=input_location_id,
                selection_id=selection_id, execution_metadata=execution_metadata, detach=True,
            )

    def _begin_run_in(
        self,
        session: Session,
        input_id: int,
        recipe_hash: str,
        *,
        store_name: str,
        input_location_id: int | None,
        selection_id: int | None,
        execution_metadata: Mapping[str, Any] | None = None,
        detach: bool = False,
        database_managed: bool = False,
    ) -> Run:
        """Stage one attempted invocation in its metadata transaction."""
        metadata = validate_execution_metadata(execution_metadata)
        store = self._store(store_name)
        if database_managed:
            if store is not self._managed_store:
                raise ValueError("a managed run requires the owning Database store")
            metadata["managed_by"] = "database"
        run_id = str(uuid.uuid4())
        data = self._get_input_in(session, input_id)
        if data is None or (recipe := session.get(Recipe, recipe_hash)) is None:
            raise KeyError("input and recipe must be registered before beginning a run")
        location_owner = input_id
        selection = None
        if selection_id is not None:
            # Only the public detached Run needs all locations on both sides of the selection.
            selection = session.get(Selection, selection_id, options=_selection_relations() if detach else ())
            if selection is None:
                raise KeyError(f"unknown selection {selection_id!r}")
            self._validate_selection(selection)
            if selection.view_input_id != input_id:
                raise ValueError("selection does not match run input")
            location_owner = selection.root_input_id
        location = None
        if input_location_id is not None:
            location = session.get(DataLocation, input_location_id)
            if location is None or location.data_object_id != location_owner:
                raise ValueError("selected location does not belong to input or selection root")
        parsed = self._validate_input_metadata(data)
        context = execution_context_json(
            metadata,
            uri=None if location is None else location.uri,
            loader_id=parsed.loader_id,
            revision=parsed.revision,
        )
        run = Run(
            id=run_id,
            input=data,
            input_location=location,
            selection=selection,
            recipe=recipe,
            result_link=None,
            store_name=store_name,
            status="running",
            started_at=time.time(),
            finished_at=None,
            reused=None,
            error_type=None,
            error_message=None,
            _execution_context_json=context,
        )
        session.add(run)
        return run

    def get_run(self, run_id: str) -> Run:
        """Look up one recorded run by ID or raise KeyError for an unknown invocation."""
        with self.session() as session:
            run = session.scalar(_run_query().where(Run.id == run_id))
            if run is None:
                raise KeyError(f"unknown run {run_id!r}")
            return run

    def runs(
        self, *, input_id: int | None = None, recipe_hash: str | None = None, status: str | None = None
    ) -> list[Run]:
        """List runs by start time and ID, optionally filtering by input, recipe hash and status."""
        stmt = _run_query().order_by(Run.started_at, Run.id)
        if input_id is not None:
            stmt = stmt.where(Run.input_id == input_id)
        if recipe_hash is not None:
            stmt = stmt.where(Run.recipe_hash == recipe_hash)
        if status is not None:
            if status not in ("running", "succeeded", "failed"):
                raise ValueError("unknown run status")
            stmt = stmt.where(Run.status == status)
        with self.session() as session:
            return list(session.scalars(stmt))

    @staticmethod
    def _validate_input_metadata(data: DataObject) -> InputIdentity:
        """Return the identity checked against this read of the input hierarchy."""
        parsed = parse_input_identity(data.signature)
        signature, logical, kind = parsed.signature, parsed.logical, parsed.kind
        if logical is None:
            invalid_hierarchy = data.timestep_id is not None
        else:
            timestep = data.timestep
            invalid_hierarchy = (
                timestep is None
                or timestep.simulation is None
                or timestep.logical_id != logical.timestep_id
                or timestep.simulation.logical_id != logical.simulation_id
                or timestep.simulation.project_id != logical.project_id
            )
        if sim_identity_key(signature) != data.identity_key or data.kind != kind or invalid_hierarchy:
            raise ValueError("stored input hierarchy conflicts with its identity")
        if kind == "snapshot":
            if data.parent_id is not None:
                raise ValueError("root snapshot cannot have a parent")
        else:
            parent = data.parent
            if (
                parent is None
                or parent.parent_id is not None
                or parent.kind != "snapshot"
                or parent.timestep_id != data.timestep_id
                or sim_identity_key(parent.signature) != sim_identity_key(parsed.root_signature)
                or parent.identity_key != sim_identity_key(parsed.root_signature)
            ):
                raise ValueError("view parent conflicts with its root")
        return parsed

    @staticmethod
    def _validate_run_metadata(run: Run) -> tuple[Any, ...]:
        signature = AnalysisRepository._validate_input_metadata(run.input).signature
        location_owner = run.input_id
        if run.selection_id is not None:
            selection = run.selection
            if selection is None or selection.id != run.selection_id or selection.view_input_id != run.input_id:
                raise ValueError("stored run selection conflicts with its input")
            AnalysisRepository._validate_selection(selection)
            location_owner = selection.root_input_id
        if run.input_location_id is not None:
            location = run.input_location
            if location is None or location.data_object_id != location_owner:
                raise ValueError("stored run location conflicts with its input")
        recipe = CalculatorSignature.from_json(run.recipe.signature_text)
        if not recipe.stable or recipe.hash != run.recipe_hash:
            raise ValueError("stored recipe metadata is inconsistent")
        return signature

    def _ref_store(self, run: Run, ref: RecordRef) -> ResultStore:
        """Check the association before a single existence test or payload read."""
        if ref.version_id is None:
            raise ValueError("ORM result associations require a pinned version")
        signature = self._validate_run_metadata(run)
        if ref.cache_key != RecordRef(signature, run.recipe_hash).cache_key:
            raise ValueError("result reference does not match run input/recipe")
        return self._store(run.store_name)

    def _validate_ref(self, run: Run, ref: RecordRef, *, publishing: bool = False) -> None:
        store = self._ref_store(run, ref)
        if ref not in store:  # metadata/identity validation, no value decode
            raise KeyError(f"missing saved version {ref.version_id!r}")
        if not publishing and isinstance(store, SQLAlchemyResultStore) and store.pending_operation(ref) is not None:
            raise ValueError("cannot link a pending Database-managed version")

    def finish_run(
        self,
        run_id: str,
        ref: RecordRef,
        *,
        reused: bool | None = None,
        _publish: Callable[[Session], None] | None = None,
        _operation_id: str | None = None,
    ) -> Run:
        """Link a confirmed pinned version to an independent run."""
        if reused is not None and type(reused) is not bool:
            raise ValueError("reused must be bool or None")
        run = self.get_run(run_id)
        if (_publish is None) != (_operation_id is None) or (
            _publish is not None and self._store(run.store_name) is not self._managed_store
        ):
            raise ValueError("managed publication requires the owning Database and an exact operation")
        self._validate_ref(run, ref, publishing=_publish is not None)
        with self._registration() as session:
            if _operation_id is None:
                _require_independent_run(session, run)
            else:
                _check_operation(session, run, _operation_id, ref, reused)
            changed = session.execute(
                update(Run)
                .where(Run.id == run_id, Run.status == "running")
                .values(status="succeeded", finished_at=time.time(), reused=reused)
                .returning(Run.id)
            ).scalar_one_or_none()
            if changed is not None:
                session.add(ResultLink(run_id=run_id, ref_json=ref.to_json(), store_schema=RESULT_STORE_SCHEMA))
            else:
                terminal = session.get(Run, run_id)
                link = session.get(ResultLink, run_id)
                if (
                    terminal is None
                    or terminal.status != "succeeded"
                    or link is None
                    or link.store_schema != RESULT_STORE_SCHEMA
                    or RecordRef.from_json(link.ref_json) != ref
                    or (reused is not None and terminal.reused != reused)
                ):
                    raise ValueError("run is terminal; conflicting completion is not allowed")
            if _publish is not None:
                # The run link and the caller's metadata describe the same pinned payload.
                # The store lookup above finished before we acquired the writer.
                session.flush()
                _publish(session)
        return self.get_run(run_id)

    def fail_run(self, run_id: str, error: Exception, *, _database_managed: bool = False) -> Run:
        """Record a failure for an independent run."""
        with self._registration() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise ValueError("only a running run can fail")
            if _database_managed:
                if (
                    run.execution_context.get("managed_by") != "database"
                    or self._store(run.store_name) is not self._managed_store
                ):
                    raise ValueError("a managed failure requires the owning Database")
                columns = save_operations.c
                receipt = select(columns.id).where(columns.run_id == run_id, columns.ref_json.is_not(None))
                if session.scalar(receipt.limit(1)) is not None:
                    raise ValueError("a managed run with a saved receipt requires Database recovery")
            else:
                _require_independent_run(session, run)
            changed = session.execute(
                update(Run)
                .where(Run.id == run_id, Run.status == "running")
                .values(
                    status="failed", finished_at=time.time(), error_type=type(error).__name__, error_message=str(error)
                )
                .returning(Run.id)
            ).scalar_one_or_none()
            if changed is None:
                raise ValueError("only a running run can fail")
        return self.get_run(run_id)

    def run(
        self,
        calculator: CalculatorBase,
        sim: Any,
        *,
        sim_identity: SimIdentityProvider,
        store_name: str,
        reuse: bool = True,
        options: RunOptions | None = None,
        execution_metadata: Mapping[str, Any] | None = None,
    ) -> RecordedRun:
        """Track an invocation with copied tool_versions/random_seed metadata.

        Context records this invocation even on a cache hit. No managed location
        is selected for a caller-supplied snapshot, so context URI is null.
        """
        metadata = validate_execution_metadata(execution_metadata)
        backend = self._store(store_name)
        measurement = calculator._checked_signature()
        signature = _effective_identity(sim, sim_identity)
        ancestor = getattr(sim, "ancestor", sim)
        filename: Any = getattr(ancestor, "filename", None)
        location = os.path.abspath(os.fspath(filename)) if _is_file_name(filename) else None
        data = self.register_input(signature, location=location)
        recipe = self.register_recipe(measurement)
        run = self.begin_run(data.id, recipe.hash, store_name=store_name, execution_metadata=metadata)
        # The registered parent is already pinned, including for nested views.
        parent = run.input.parent
        provider = _pinned_provider(
            sim, signature, sim_identity, root_signature=parent.signature if parent is not None else None
        )
        return self._execute_run(
            run, lambda: calculator.run(sim, store=backend, sim_identity=provider, reuse=reuse, options=options)
        )

    def _execute_run(self, run: Run, execute: Callable[[], Result]) -> RecordedRun:
        """Complete an already committed run, preserving one failure/recovery path."""
        try:
            result = execute()
        except Exception as exc:
            try:
                self.fail_run(run.id, exc)
            except Exception as metadata_error:
                raise RunPersistenceError(run.id) from metadata_error
            raise RunExecutionError(run.id) from exc
        if result.errors:
            try:
                failed = self.fail_run(run.id, RuntimeError(str(result.errors)))
            except Exception as exc:
                raise RunPersistenceError(run.id, result=result) from exc
            return RecordedRun(failed, result)
        try:
            if result.store_ref is None:
                raise ValueError("successful tracked computation did not return a saved version")
            completed = self.finish_run(run.id, result.store_ref, reused=result.from_store)
        except Exception as exc:
            raise RunPersistenceError(run.id, result_ref=result.store_ref, result=result) from exc
        return RecordedRun(completed, result)

    @staticmethod
    def _link_ref(run: Run) -> RecordRef:
        if run.status != "succeeded" or run.result_link is None:
            raise ValueError("run has no completed result association")
        if run.result_link.store_schema != RESULT_STORE_SCHEMA:
            raise ValueError("unsupported linked result-store schema")
        try:
            return RecordRef.from_json(run.result_link.ref_json)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid stored result reference") from exc

    def fetch_result(self, run_id: str) -> Result:
        """Validate and fetch the pinned result linked to a successful run."""
        run = self.get_run(run_id)
        ref = self._link_ref(run)
        return self._ref_store(run, ref).fetch(ref)

    def audit(self) -> list[AssociationIssue]:
        """Inspect associations without decoding values or mutating either store."""
        issues: list[AssociationIssue] = []
        runs = self.runs()
        pending: set[str] = set()
        with self.session() as session:
            if has_save_operations(session.connection()):
                columns = save_operations.c
                unconfirmed = select(columns.run_id).where(columns.completed.is_(False), columns.run_id.is_not(None))
                pending.update(session.scalars(unconfirmed))
        for run in runs:
            if run.status == "running":
                issues.append(AssociationIssue(run.id, "unfinished", "explicit inspection/recovery required"))
                continue
            if run.status == "failed":
                if run.result_link is not None:
                    issues.append(AssociationIssue(run.id, "invalid_link", "failed run has a result link"))
                continue
            if run.id in pending:
                issues.append(AssociationIssue(run.id, "pending_publication", "succeeded before Database publication"))
                continue
            if run.result_link is None:
                issues.append(AssociationIssue(run.id, "missing_link", "succeeded run lacks a result link"))
                continue
            if run.store_name not in self._stores:
                issues.append(AssociationIssue(run.id, "missing_store", run.store_name))
                continue
            try:
                self._validate_ref(run, self._link_ref(run))
            except KeyError as exc:
                issues.append(AssociationIssue(run.id, "missing_payload", str(exc)))
            except (ValueError, TypeError) as exc:
                issues.append(AssociationIssue(run.id, "invalid_link", str(exc)))
            except Exception as exc:
                issues.append(AssociationIssue(run.id, "unreadable_payload", str(exc)))
        return issues

    def unlinked_versions(self, run_id: str) -> list[RecordRef]:
        """Matching unreferenced versions are candidates, not proof of run ownership."""
        run = self.get_run(run_id)
        backend = self._store(run.store_name)
        address = RecordRef(self._validate_run_metadata(run), run.recipe_hash)
        with self.session() as session:
            linked = {
                RecordRef.from_json(text)
                for text in session.scalars(
                    select(ResultLink.ref_json).join(ResultLink.run).where(Run.store_name == run.store_name)
                )
            }
        return [ref for ref in backend.list_versions(address) if ref not in linked]
