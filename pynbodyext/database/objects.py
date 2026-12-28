"""Detached database handles and consistent, metadata-only collection browsing."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

from sqlalchemy import case, func, select

from pynbodyext.calculate.result.signature import CalculatorSignature
from pynbodyext.calculate.runtime.persistence import particle_overlap
from pynbodyext.calculate.store.base import RecordRef, SignatureMismatchError
from pynbodyext.orm.loading import parse_input_identity
from pynbodyext.orm.models import DataObject, Simulation as SimulationRow, Timestep

from ._query_batch import matching_rows
from .member_models import StagedMemberInput
from .models import ResultAlias, ResultSummary, SaveOperation
from .recipe_queries import signature_of

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from sqlalchemy import Select
    from sqlalchemy.orm import Session

    from pynbodyext.calculate.interfaces import SavedInput
    from pynbodyext.calculate.runtime.persistence import ParticleOverlap


Item = TypeVar("Item")


class Matches(Sequence[Item], Generic[Item]):
    """Ordered metadata hits shared by members, results and visual products."""

    def __init__(self, items: Iterable[Item]) -> None:
        self._items = tuple(items)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Item]:
        """Iterate over the stored matches in query order."""
        return iter(self._items)

    @overload
    def __getitem__(self, index: int) -> Item: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Item, ...]: ...

    def __getitem__(self, index: int | slice) -> Item | tuple[Item, ...]:
        """Return one match by position or a tuple of matches for a slice."""
        return self._items[index]

    def one(self) -> Item:
        """Return the sole match or raise ValueError for zero or multiple matches."""
        if len(self) != 1:
            raise ValueError(f"expected one match, found {len(self)}")
        return self._items[0]


def input_locator(database_id: str, input_key: str) -> tuple[str, ...]:
    """The database namespace and exact input address for joining metadata."""
    return (database_id, "input", input_key)


def _input_name(row: DataObject) -> str:
    parsed = parse_input_identity(row.signature)
    if row.parent_id is not None:
        return row.identity_key
    return parsed.logical.timestep_id if parsed.logical else Path(parsed.signature[1]).name


class Input:
    """A registered root or view. Reading results never loads particles."""

    def __init__(self, database: Any, input_id: int, *, _key: str | None = None) -> None:
        self._database = database
        self._input_id = input_id
        # Collections already read the immutable key alongside the ID. Keep no ORM row.
        self._key = database._repo.get_input(input_id).identity_key if _key is None else _key

    @property
    def input_id(self) -> int:
        """Return the database row ID for this exact input."""
        return self._input_id

    @property
    def _row(self) -> Any:
        self._database._check()
        return self._database._repo.get_input(self.input_id)

    @property
    def key(self) -> str:
        """Return the registered identity key for this root or particle view."""
        return self._key

    @property
    def object_locator(self) -> tuple[str, ...]:
        """A hashable, database-qualified key for joining result metadata."""
        return input_locator(self._database.database_id, self.key)

    def _study_address(self) -> tuple[str, str, tuple[str, ...]]:
        return self._database.database_id, self.key, ("input", self.key)

    @property
    def name(self) -> str:
        """Return the root's logical timestep or file name, or the identity key for a view."""
        return _input_name(self._row)

    @property
    def results(self) -> Any:
        """Access saved results for this input without reloading its particles."""
        return Results(self)

    @property
    def members(self) -> Any:
        """Browse or explicitly register selections directly under this input."""
        return self._database._members_for(self)

    @property
    def selections(self) -> Any:
        """Browse registered child inputs whose parent is this input."""
        return InputCollection(self._database, parent=self.input_id)

    @property
    def catalogues(self) -> Any:
        """Browse catalogues registered against this input."""
        return self._database._catalogues_for(self)

    @property
    def halos(self) -> Any:
        """Browse the halos in the snapshot's default catalogue."""
        return self.catalogues._default().halos

    @property
    def subhalos(self) -> Any:
        """Browse subhalos across all hosts in the snapshot's default catalogue."""
        return self.catalogues._default().subhalos

    def load(self, *, location_id: int | None = None) -> Any:
        """Reload the registered root or exact selection, preserving its units."""
        return self._database._load(self.input_id, location_id=location_id)[0]

    def _exact_description(self) -> SavedInput:
        """Resolve the validated membership without loading or registering particles."""
        return self._database._description(self.input_id)

    def overlap(self, other: Input) -> ParticleOverlap:
        """Compare distinct particles on one snapshot revision without loading either object.

        The caller is the left side. Fractions with an empty denominator are
        undefined (None). Only same_sequence also considers order and duplicates.
        Unknown catalogue membership raises instead of implying an empty set.
        """
        if not isinstance(other, Input):
            raise TypeError("particle overlap requires another database Input")
        if other._database is not self._database:
            raise ValueError("particle input belongs to another database")
        left = self._exact_description()
        return particle_overlap(left, left if self is other else other._exact_description())

    def _materialized(self) -> Input:
        return self

    def __repr__(self) -> str:
        row = self._row
        return f"<{row.kind} {_input_name(row)!r} key={self.key!r}>"


class InputCollection:
    def __init__(
        self, database: Any, *, roots: bool = False, parent: int | None = None, simulation_id: int | None = None
    ) -> None:
        self._database = database
        self._roots = roots
        self._parent = parent
        self._simulation_id = simulation_id

    def _rows(self) -> list[DataObject]:
        db = self._database
        db._check()
        stmt = select(DataObject).order_by(DataObject.id)
        if self._roots:
            stmt = stmt.where(DataObject.parent_id.is_(None))
        if self._parent is not None:
            stmt = stmt.where(DataObject.parent_id == self._parent)
        if self._simulation_id is not None:
            stmt = stmt.join(Timestep).where(Timestep.simulation_id == self._simulation_id)
        with db._repo.session() as session:
            if not self._roots:
                stmt = stmt.where(~select(StagedMemberInput.input_id).where(StagedMemberInput.input_id == DataObject.id).exists())
            return list(session.scalars(stmt))

    def __iter__(self) -> Any:
        """Iterate over visible input handles ordered by database row ID."""
        return iter([Input(self._database, row.id, _key=row.identity_key) for row in self._rows()])

    def __len__(self) -> int:
        return len(self._rows())

    def __getitem__(self, key: str) -> Input:
        """Resolve a full input key first, falling back to a unique display name."""
        rows = self._rows()
        exact = [row for row in rows if row.identity_key == key]
        found = exact or [row for row in rows if _input_name(row) == key]
        if not found:
            raise KeyError(key)
        if len(found) != 1:
            raise ValueError(f"ambiguous snapshot name {key!r}; select one of {[row.identity_key for row in found]}")
        row = found[0]
        return Input(self._database, row.id, _key=row.identity_key)

    def __repr__(self) -> str:
        rows = self._rows()
        return f"<{len(rows)} registered inputs>\n" + "\n".join(f"{row.kind}: {row.identity_key}" for row in rows[:20])


class Results:
    def __init__(self, source: Input) -> None:
        self._source = source

    def where(self, **predicates: Any) -> Any:
        """Discover outputs saved directly on this exact input."""
        return self._source._database.results.where(objects=[self._source], **predicates)

    def __getitem__(self, calculator_or_name: Any) -> Any:
        """Read the current result by calculator, signature or input alias, raising KeyError if absent."""
        result = self.get(calculator_or_name)
        if result is None:
            raise KeyError(calculator_or_name)
        return result

    def get(self, calculator_or_name: Any) -> Any:
        """Return the saved Result, or None if the exact result is absent."""
        return self._lookup(self._source, calculator_or_name)

    @staticmethod
    def _lookup(
        source: Input, calculator_or_name: Any, *, binding: tuple[int, SavedInput] | None = None
    ) -> Any:
        """Use a catalogue binding validated during this lookup only."""
        db = source._database
        db._check()
        if isinstance(calculator_or_name, str):
            input_id = source.input_id if binding is None else binding[0]
            with db._repo.session() as session:
                alias = session.get(ResultAlias, (input_id, calculator_or_name))
                if alias is None:
                    return None
                from pynbodyext.orm.models import Recipe

                recipe = session.get(Recipe, alias.calculator_hash)
                if recipe is None:
                    raise ValueError("result alias has no registered recipe")
                signature = CalculatorSignature.from_json(recipe.signature_text)
                if signature.hash != alias.calculator_hash:
                    raise ValueError("result alias has a mismatched recipe")
        else:
            signature = signature_of(calculator_or_name)
        desc = source._exact_description() if binding is None else binding[1]
        record = db._read_current(desc, signature)
        return None if record is None else db._attach(record.to_result(db._store.codec), desc, signature)

    def _current(self, session: Session) -> tuple[Select[Any], int, set[str]]:
        """Count visible pointers and identify unpublished versions in this snapshot."""
        db = self._source._database
        db._check()
        db._backend.begin_snapshot(session.connection())
        versions = db._store.versions_table
        pointers = select(versions.c.record_key, versions.c.version_id).select_from(db._store.current_versions())
        current = pointers.where(versions.c.sim_signature == self._source.key)
        mismatch = db._store.pointers_table.c.record_key != versions.c.record_key
        count, wrong = session.execute(current.with_only_columns(
            func.count(), func.count(case((mismatch, versions.c.version_id)))
        )).one()
        if wrong:
            raise SignatureMismatchError("current cache pointer conflicts with its saved version")
        if not count:
            return current, 0, set()

        # A missing summary also occurs for low-level writes. Hide only the
        # exact typed receipt of a producer that has not finished publication.
        receipts = select(SaveOperation.ref_json).where(
            SaveOperation.input_id == self._source.input_id, SaveOperation.pending_receipt()
        )
        pending = {
            (ref.cache_key, ref.version_id)
            for text in session.scalars(receipts)
            if text is not None
            for ref in (RecordRef.from_json(text),)
        }
        ids = {version for _, version in pending}
        # Match by version first so even a one-bind limit can count results.
        candidates = pointers.add_columns(versions.c.sim_signature)
        hidden = {
            row.version_id
            for row in matching_rows(session, candidates, versions.c.version_id, ids)
            if row.sim_signature == self._source.key and (row.record_key, row.version_id) in pending
        }
        return current, count - len(hidden), hidden

    def __len__(self) -> int:
        with self._source._database._repo.session() as session:
            _, count, _ = self._current(session)
            return count

    def __repr__(self) -> str:
        import json

        db = self._source._database
        versions = db._store.versions_table
        with db._repo.session() as session:
            current, count, hidden = self._current(session)
            preview = (
                current.outerjoin(ResultSummary, versions.c.version_id == ResultSummary.version_id)
                .add_columns(versions.c.calculator_signature_hash, versions.c.created_at, ResultSummary.summary_json)
                .order_by(versions.c.calculator_signature_hash)
                .limit(20 + len(hidden))
            )
            with session.execute(preview.execution_options(yield_per=20)) as result:
                rows = list(islice((row for row in result if row.version_id not in hidden), 20))
            hashes = [row.calculator_signature_hash for row in rows]
            aliases = select(ResultAlias.calculator_hash, ResultAlias.name).where(
                ResultAlias.input_id == self._source.input_id
            )
            names = {
                row.calculator_hash: row.name
                for row in matching_rows(session, aliases, ResultAlias.calculator_hash, hashes)
            }
        lines = []
        for row in rows:
            info = json.loads(row.summary_json) if row.summary_json is not None else {"type": "summary unavailable"}
            lines.append(
                f"{names.get(row.calculator_signature_hash, '')} | {str(info.get('calculator', ''))[:200]} | "
                f"{row.calculator_signature_hash[:12]} | {info.get('type')} shape={info.get('shape')} "
                f"{info.get('units', '')} | {row.version_id} | {row.created_at}"
            )
        return f"<{count} results: name | calculator | hash | type/shape/units | version | saved>\n" + "\n".join(lines)


class Simulation:
    def __init__(self, database: Any, row: Any) -> None:
        self._database = database
        self.id, self.name = row.id, row.logical_id

    @property
    def snapshots(self) -> InputCollection:
        """Browse root snapshots registered under this simulation's timesteps."""
        return InputCollection(self._database, roots=True, simulation_id=self.id)


class SimulationCollection:
    def __init__(self, database: Any) -> None:
        self._database = database

    def _rows(self) -> list[Any]:
        self._database._check()
        with self._database._repo.session() as session:
            return list(
                session.scalars(select(SimulationRow).where(SimulationRow.project_id == self._database.project))
            )

    def __len__(self) -> int:
        return len(self._rows())

    def __iter__(self) -> Any:
        """Iterate over simulation handles in the database."""
        return iter([Simulation(self._database, row) for row in self._rows()])

    def __getitem__(self, name: str) -> Simulation:
        """Look up a registered simulation by its logical identifier."""
        for row in self._rows():
            if row.logical_id == name:
                return Simulation(self._database, row)
        raise KeyError(name)

    def __repr__(self) -> str:
        rows = self._rows()
        return f"<{len(rows)} simulations>\n" + "\n".join(row.logical_id for row in rows[:20])
