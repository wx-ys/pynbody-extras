"""Versioned SubLink imports and catalogue bindings. No particle IO."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import insert, inspect, select, tuple_

from pynbodyext.calculate.study.definition import Timeline
from pynbodyext.orm.catalogues import typed_object_key
from pynbodyext.orm.loading import parse_input_identity
from pynbodyext.orm.models import CatalogueObject
from pynbodyext.sql import insert_once
from pynbodyext.sublink import Key, SubLinkNode, SubLinkTree

from ._query_batch import matching_rows
from .catalogues import Catalogue, Halo
from .models import DatabaseNamespace, ObjectSelection, TreeCatalogue, TreeNode, TreeVersion
from .study import Study

if TYPE_CHECKING:
    from collections.abc import Iterable
    from os import PathLike

    from pynbodyext.calculate.nodes.base import CalculatorBase
    from pynbodyext.calculate.result.signature import CalculatorSignature

    from .database import Database

_COLUMNS = tuple(f.name for f in fields(SubLinkNode))
_NAMESPACE = select(DatabaseNamespace.uuid).where(DatabaseNamespace.id == 1)


class StoredTree(SubLinkTree):
    """An imported topology with optional links to registered subhalo catalogues."""

    def __init__(
        self,
        db: Database,
        version: TreeVersion,
        bindings: dict[int, int],
        nodes: Iterable[SubLinkNode],
        database_id: str | None = None,
    ) -> None:
        super().__init__(nodes)
        # Keep the origin of this topology available for detached comparisons.
        self.database_id = db.database_id if database_id is None else database_id
        self.project = version.project
        self.name, self.revision, self.source = version.name, version.revision, version.source
        self.root_key = None if version.root_subhalo_id is None else self._follow(version.root_subhalo_id).key
        self._db = db
        self._bindings = bindings

    def object(self, key: Key) -> Halo:
        """Resolve a registered subhalo without creating an input or loading particles."""
        node = self[key]
        if node.snap_num not in self._bindings:
            raise KeyError(f"no catalogue bound for snapshot {node.snap_num}")
        return Catalogue(self._db, self._bindings[node.snap_num]).subhalos[node.subfind_id]

    def study(
        self, *, calculations: Mapping[str, CalculatorBase | CalculatorSignature | str], root: Key | None = None
    ) -> Study:
        """Freeze the main branch, including gaps, in a normal Database Study."""
        points = []
        objects = []
        for node, obj, reason in self._branch_inputs(root):
            points.append((node.snap_num, node.subfind_id, reason))
            if obj is not None:
                objects.append(obj)
        timeline = Timeline(self._db.project, self.name, self.revision, tuple(points))
        return Study.create(self._db, objects, calculations, timeline=timeline)

    def _branch_inputs(self, root: Key | None) -> Iterable[tuple[SubLinkNode, Halo | None, str | None]]:
        """Resolve the registered portion of a main branch without loading particles."""
        self._db._check()
        start = self.root_key if root is None else root
        if start is None:
            raise ValueError("choose a root (SnapNum, SubfindID) for this tree")
        branch = self.main_branch(start)
        addresses = {
            node.key: (self._bindings[node.snap_num], typed_object_key(node.subfind_id))
            for node in branch
            if node.snap_num in self._bindings
        }
        cat, number = CatalogueObject.catalogue_fk, CatalogueObject.typed_object_key
        query = (
            select(cat, number, CatalogueObject.id, ObjectSelection.input_id)
            .outerjoin(ObjectSelection, ObjectSelection.object_id == CatalogueObject.id)
            .where(CatalogueObject.kind == "subhalo")
        )
        with self._db._repo.session() as session:
            rows = matching_rows(session, query, tuple_(cat, number), addresses.values(), width=2)
            found = {(c, n): (obj, input_id) for c, n, obj, input_id in rows}
        for node in branch:
            address = addresses.get(node.key)
            if address is None:
                yield node, None, "unbound_catalogue"
            elif address not in found:
                yield node, None, "unregistered_subhalo"
            elif found[address][1] is None:
                yield node, None, "unknown_membership"
            else:
                catalogue = Catalogue(self._db, address[0])
                yield node, Halo(catalogue, found[address][0], node.subfind_id, kind="subhalo"), None

    def locate(self, subhalo: Halo) -> SubLinkNode:
        """Resolve the reverse link using the catalogue revision and exact typed ID."""
        if subhalo._database is not self._db or subhalo.kind != "subhalo" or type(subhalo.number) is not int:
            raise ValueError("expected a subhalo with an integer ID from this database")
        for snap, catalogue_id in self._bindings.items():
            if catalogue_id == subhalo.catalogue.catalogue_id:
                return self[snap, subhalo.number]
        raise KeyError("subhalo catalogue is not bound to this tree")


def _bindings(db: Database, tree: SubLinkTree, catalogues: Mapping[int, Catalogue]) -> dict[int, int]:
    if not catalogues:
        return {}
    snapshots = {node.snap_num for node in tree}
    bindings = {}
    roots: set[int] = set()
    simulations = set()
    for snap, catalogue in catalogues.items():
        if type(snap) is not int or snap not in snapshots or catalogue._database is not db:
            raise ValueError("expected a tree snapshot and a catalogue from this database")
        row = catalogue._row
        if row.root_input_id in roots:
            raise ValueError("one snapshot cannot represent two different SubLink times")
        roots.add(row.root_input_id)
        logical = parse_input_identity(row.root_input.signature).logical
        if logical is not None:
            simulations.add((logical.project_id, logical.simulation_id))
            if logical.timestep_id.isdecimal() and int(logical.timestep_id) != snap:
                raise ValueError("catalogue snapshot number conflicts with SubLink SnapNum")
        bindings[snap] = row.id
    if len(simulations) > 1:
        raise ValueError("tree catalogues must belong to the same simulation")
    return bindings


def import_sublink(
    db: Database,
    source: str | PathLike[str] | Mapping[str, Any],
    *,
    name: str,
    revision: str,
    root: Key | None,
    catalogues: Mapping[int, Catalogue] | None,
) -> StoredTree:
    db._check_write()
    if any(not isinstance(v, str) or not v.strip() for v in (name, revision)):
        raise ValueError("tree name and revision must be nonempty strings")
    tree = SubLinkTree.read(source, root=root)
    bindings = _bindings(db, tree, catalogues or {})
    path = None if isinstance(source, Mapping) else str(Path(source).absolute())
    with db._repo.session() as session, session.begin():
        stmt = insert_once(session, TreeVersion).values(
            project=db.project,
            name=name,
            revision=revision,
            source=path,
            root_subhalo_id=tree[root].subhalo_id if root is not None else None,
        )
        version = session.scalar(stmt.returning(TreeVersion))
        if version is None:
            raise ValueError("tree version already exists, choose a new revision")
        version_id = version.id
        connection = session.connection()
        rows = ({"version_id": version_id, **{k: getattr(node, k) for k in _COLUMNS}} for node in tree)
        while batch := list(islice(rows, 1000)):
            connection.execute(insert(TreeNode), batch)
        for snap, cat_id in bindings.items():
            session.add(TreeCatalogue(version_id=version_id, snap_num=snap, catalogue_id=cat_id))
        namespace = session.execute(_NAMESPACE).scalar_one()
        return StoredTree(db, version, bindings, tree, namespace)


def load_tree(db: Database, name: str, revision: str) -> StoredTree:
    db._check()
    with db._repo.session() as session:
        if not inspect(session.connection()).has_table(TreeVersion.__tablename__):
            raise KeyError((name, revision))
        version = session.scalar(select(TreeVersion).filter_by(project=db.project, name=name, revision=revision))
        if version is None:
            raise KeyError((name, revision))
        bindings = dict(
            session.execute(select(TreeCatalogue.snap_num, TreeCatalogue.catalogue_id).filter_by(version_id=version.id))
            .tuples()
            .all()
        )
        namespace = session.execute(_NAMESPACE).scalar_one()
        columns = [getattr(TreeNode, name) for name in _COLUMNS]
        rows = session.execute(
            select(*columns).where(TreeNode.version_id == version.id).execution_options(yield_per=1000)
        )
        return StoredTree(db, version, bindings, (SubLinkNode(*row) for row in rows), namespace)
