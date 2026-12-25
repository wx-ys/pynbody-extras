"""Navigate exact particle inputs and their independently confirmed origins."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, overload

from sqlalchemy import inspect, select

from pynbodyext._assembly import builtin_calculator
from pynbodyext.calculate.nodes.expr import ConstantProperty
from pynbodyext.calculate.nodes.filters import FilterBase
from pynbodyext.calculate.result.signature import CalculatorSignature
from pynbodyext.orm.models import DataObject

from .member_models import SelectionOrigin
from .member_storage import metadata_json, prepare_observations, publish_origins, read_context
from .objects import Input

if TYPE_CHECKING:
    from pynbodyext.calculate.runtime.selection_observations import SelectionContext

    from .database import Database


def _selector(selector: Any) -> tuple[FilterBase, CalculatorSignature]:
    result = builtin_calculator("pynbodyext.filters.FamilyFilter")(selector) if isinstance(selector, str) else selector
    if not isinstance(result, FilterBase):
        raise TypeError("member selector must be a Filter instance or a family name")
    signature = result._checked_signature()
    if not signature.stable:
        raise ValueError("member selector requires a stable filter signature")
    return result, signature


class Origin:
    """One observed filter application, reached without opening particle data."""

    def __init__(self, db: Database, row: SelectionOrigin) -> None:
        self._database = db
        self._row = row

    @property
    def id(self) -> str:
        """Return the database identifier of this selection origin."""
        return self._row.id

    @property
    def source_locator(self) -> tuple[str, ...]:
        """Return the stored locator of the input on which this selection was made."""
        return tuple(json.loads(self._row.source_locator_json))

    @property
    def parent_origin_id(self) -> str | None:
        """Return the recorded parent selection's origin ID or None for an unlinked selection."""
        return self._row.parent_origin_id

    @property
    def filter_signature(self) -> CalculatorSignature:
        """Reconstruct the filter's calculator signature from its stored JSON."""
        return CalculatorSignature.from_json(self._row.filter_signature)

    @property
    def parameters(self) -> tuple[Any, ...]:
        """Reconstruct the ordered parameter values resolved when the filter ran."""
        from pynbodyext.calculate.runtime.selection_observations import ResolvedParameter

        return tuple(ResolvedParameter.from_dict(p) for p in json.loads(self._row.parameters_json))

    @property
    def context(self) -> SelectionContext:
        """Read the recorded particle frame and selection context for this origin."""
        self._database._check()
        with self._database._repo.session() as session:
            return read_context(session, self._row.context_json)

    @property
    def members(self) -> Members:
        """Browse nested selections made from this specific origin."""
        return Members(member_from_origins(self._database, [self._row]))

    @property
    def used_by(self) -> Any:
        """Find confirmed output versions that used this particular selection origin."""
        return member_from_origins(self._database, [self._row]).used_by

    def load(self, *, frame: str = "snapshot", location_id: int | None = None) -> Any:
        """Reload this origin's particles in the requested frame from the selected input location."""
        return member_from_origins(self._database, [self._row]).load(frame=frame, location_id=location_id)

    def __repr__(self) -> str:
        return f"<selection origin {self.id} {self.filter_signature.pretty()}>"


class Member(Input):
    """An exact ordered particle sequence with one or more matching origins."""

    def __init__(self, db: Database, rows: Sequence[SelectionOrigin], key: str) -> None:
        super().__init__(db, rows[0].member_input_id, _key=key)
        self.origins = tuple(Origin(db, row) for row in rows)

    @property
    def origin(self) -> Origin:
        """Return the sole selection origin or raise ValueError if several origins share this member."""
        if len(self.origins) != 1:
            raise ValueError(f"ambiguous member origin; choose one of {[o.id for o in self.origins]}")
        return self.origins[0]

    @property
    def count(self) -> int:
        """Return the recorded particle count of this exact selection without loading particles."""
        return self.origins[0]._row.particle_count

    @property
    def used_by(self) -> Any:
        """Find saved outputs that used any of this member's origins across confirmed versions."""
        from .result_queries import used_by

        return used_by(self)

    def load(self, *, frame: str = "snapshot", location_id: int | None = None) -> Any:
        """Load original particle coordinates or replay this origin's observed frame."""
        if frame == "selection":
            from .selection_frames import load_in_frame

            return load_in_frame(self._database, self.input_id, self.origin.context, location_id=location_id)
        if frame not in ("snapshot", "original"):
            raise ValueError("member frame must be 'snapshot' or 'selection'")
        sim = super().load(location_id=location_id)
        root = sim.ancestor
        layout = tuple((str(family), len(root[family])) for family in root.families())
        if any(tuple(map(tuple, json.loads(o._row.context_json)["family_layout"])) != layout for o in self.origins):
            raise ValueError("loaded root family layout differs from observed membership; use its original revision")
        return sim

    def __repr__(self) -> str:
        return f"<member of {self.count} particles with {len(self.origins)} origin(s)>"


def member_from_origins(db: Database, rows: Iterable[SelectionOrigin], *, key: str | None = None) -> Member:
    """Construct a handle for rows already selected from one metadata snapshot."""
    origins = tuple(rows)
    if len({row.member_input_id for row in origins}) != 1:
        raise ValueError("member origins must identify one exact particle input")
    if key is None:
        with db._repo.session() as session:
            key = session.scalars(
                select(DataObject.identity_key).where(DataObject.id == origins[0].member_input_id)
            ).one()
    return Member(db, origins, key)


class MemberMatches(Sequence[Member]):
    """An immutable list with one entry per matching origin."""

    def __init__(self, members: Iterable[Member]) -> None:
        self._members = tuple(members)

    def __len__(self) -> int:
        return len(self._members)

    @overload
    def __getitem__(self, index: int) -> Member: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Member, ...]: ...
    def __getitem__(self, index: int | slice) -> Member | tuple[Member, ...]:
        """Return one matched member by position or a tuple of members for a slice."""
        return self._members[index]

    def one(self) -> Member:
        """Require exactly one matching origin and return the corresponding member."""
        if len(self) != 1:
            raise ValueError(f"expected one member origin, found {len(self)}: {[m.origin.id for m in self]}")
        return self._members[0]


class _RegisterMember(ConstantProperty[int]):
    """Consume the selected view without issuing a scientific empty-input warning."""

    warns_on_empty_input = False


class Members:
    """Confirmed origins immediately below one scientific source or origin branch."""

    def __init__(self, source: Input) -> None:
        self._source = source
        self._database = source._database

    def _rows(self, filter_selector: Any = None, transform: Any = None, context: Any = None) -> list[Any]:
        from .recipe_queries import _matches_steps, matches_calculator, transform_selector

        db = self._database
        db._check()
        if transform is not None:
            transform = transform_selector(transform)
        if not inspect(db._engine).has_table(SelectionOrigin.__tablename__):
            return []
        stmt = (
            select(SelectionOrigin, DataObject.identity_key)
            .join(DataObject, SelectionOrigin.member_input_id == DataObject.id)
            .where(SelectionOrigin.source_locator_json == metadata_json(self._source.object_locator))
            .order_by(SelectionOrigin.id)
        )
        parents: set[str | None] | None = None
        if isinstance(self._source, Member):
            if len(self._source.origins) == 1:
                stmt = stmt.where(SelectionOrigin.parent_origin_id == self._source.origin.id)
            else:
                # Keep one ordered read. Unpinned work has no scientific parent and
                # must appear exactly once even when the group exceeds SQLite's bind limit.
                parents = {o.id for o in self._source.origins}
                parents.add(None)
        if filter_selector is not None and not isinstance(filter_selector, type):
            stmt = stmt.where(SelectionOrigin.filter_hash == filter_selector.hash)
        result = []
        with db._repo.session() as session:
            for row, key in session.execute(stmt):
                if parents is not None and row.parent_origin_id not in parents:
                    continue
                if isinstance(filter_selector, type):
                    signature = CalculatorSignature.from_json(row.filter_signature)
                    if not matches_calculator(signature.payload, filter_selector):
                        continue
                if transform is not None or context is not None:
                    actual = read_context(session, row.context_json)
                    if context is not None and (not actual.complete or not context.complete or actual != context):
                        continue
                    if transform is not None:
                        if any(step.signature is None for step in actual.steps):
                            continue
                        methods = [
                            CalculatorSignature.from_json(step.signature).payload
                            for step in actual.steps
                            if step.signature is not None
                        ]
                        if not _matches_steps(methods, transform):
                            continue
                result.append((row, key))
        return result

    def where(self, *, filter: Any = None, transform: Any = None, context: Any = None) -> MemberMatches:
        """Find member origins matching a filter, transformation or recorded selection context."""
        if filter is not None and not isinstance(filter, type):
            _, filter = _selector(filter)
        return MemberMatches(
            member_from_origins(self._database, [row], key=key) for row, key in self._rows(filter, transform, context)
        )

    def __getitem__(self, selector: Any) -> Member:
        """Resolve a selector to one registered particle set, retaining all matching origins."""
        _, signature = _selector(selector)
        rows = self._rows(signature)
        if not rows:
            raise KeyError(
                f"no registered member for {signature.pretty()}; use members.register(selector)"
            )
        if len({row.member_input_id for row, _ in rows}) != 1:
            raise ValueError(f"ambiguous member inputs; choose among origins {[row.id for row, _ in rows]}")
        return member_from_origins(self._database, (row for row, _ in rows), key=rows[0][1])

    def register(self, selector: Any) -> Member:
        """Establish a member in snapshot coordinates, keeping no Run or result."""
        db = self._database
        db._check_write()
        selector, signature = _selector(selector)
        source = self._source
        parent_id = source.origin.id if isinstance(source, Member) and len(source.origins) == 1 else None
        original = []
        for existing, key in self._rows(signature):
            candidate = member_from_origins(db, [existing], key=key)
            if candidate.origin.parent_origin_id == parent_id and not candidate.origin.context.steps:
                original.append(candidate)
        if len(original) == 1:
            return original[0]

        # The constant only consumes the view. It reads no field; EvalEngine resolves the filter and parameters once.
        exact = source._materialized()
        consumer = _RegisterMember(0).filter(selector)
        result = consumer.run(source, mode="manual", errors="raise")
        with db._repo._registration() as session:
            staged = prepare_observations(db, session, result._save_input, exact.input_id, result)
            if staged is None:
                raise ValueError("filter did not record an exact particle selection")
            publish_origins(session, staged)
            direct = {
                u["origin_id"]
                for u in staged["uses"]
                if u["role"] == "output_filter"
                and u["output_path_json"] == "[]"
                and u["occurrence_path_json"] == metadata_json(("scope", "filter"))
            }
            if len(direct) != 1:
                raise ValueError("explicit registration requires one direct filter consumption")
            row = session.scalars(select(SelectionOrigin).where(SelectionOrigin.id == direct.pop())).one()
            if row.filter_hash != signature.hash:
                raise ValueError("observed direct filter differs from the registered selector")
        return member_from_origins(db, [row])

    def __iter__(self) -> Iterator[Member]:
        """Iterate over registered members in selection-origin order, one entry per origin."""
        return iter(self.where())

    def __repr__(self) -> str:
        return f"<members of {self._source.name!r}>"
