"""User-facing metadata; values stay in the existing ResultStore tables."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from pynbodyext.orm.models import Catalogue, CatalogueObject, DataObject, Recipe, Run
from pynbodyext.sql.types import INT64

if TYPE_CHECKING:
    from sqlalchemy import ColumnElement

    from pynbodyext.calculate.store import RecordRef


class Base(DeclarativeBase):
    """Database-only tables; importing the facade does not change bare ORM schemas."""


class InputInfo(Base):
    __tablename__ = "pynbodyext_database_inputs"
    input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id), primary_key=True)
    description: Mapped[str] = mapped_column(Text)
    default_catalogue_id: Mapped[int | None] = mapped_column(ForeignKey(Catalogue.id))


class ResultAlias(Base):
    __tablename__ = "pynbodyext_database_aliases"
    input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id), primary_key=True)
    name: Mapped[str] = mapped_column(Text, primary_key=True)
    calculator_hash: Mapped[str] = mapped_column(String(64))


class SaveOperation(Base):
    __tablename__ = "pynbodyext_database_saves"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id))
    signature_text: Mapped[str] = mapped_column(Text)
    summary_json: Mapped[str] = mapped_column(Text, default="{}")
    name: Mapped[str | None] = mapped_column(Text)
    run_id: Mapped[str | None] = mapped_column(ForeignKey(Run.id))
    ref_json: Mapped[str | None] = mapped_column(Text)
    reused: Mapped[bool] = mapped_column(Boolean, default=False)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)

    @classmethod
    def pending_receipt(cls) -> ColumnElement[bool]:
        """Unconfirmed writes hide their receipt.

        Reuse never hides an existing result.
        """
        return cls.completed.is_(False) & cls.reused.is_(False) & cls.ref_json.is_not(None)

    @staticmethod
    def receipt_texts(ref: RecordRef) -> tuple[str, ...]:
        """Match historical JSON spellings of one typed Database receipt.

        Only a halo number can be a float. JSON preserves the sign of zero
        while RecordRef equality deliberately treats both signs as one ID.
        """
        text = ref.to_json()
        signature = ref.sim_signature
        if len(signature) >= 3 and signature[-3] == "halo" and type(signature[-2]) is float and signature[-2] == 0.0:
            opposite = replace(ref, sim_signature=(*signature[:-2], -signature[-2], signature[-1]))
            if opposite == ref:
                return text, opposite.to_json()
        return (text,)


class CatalogueBinding(Base):
    __tablename__ = "pynbodyext_database_catalogues"
    catalogue_id: Mapped[int] = mapped_column(ForeignKey(Catalogue.id), primary_key=True)
    adapter_json: Mapped[str] = mapped_column(Text)


class ObjectSelection(Base):
    __tablename__ = "pynbodyext_database_object_selections"
    object_id: Mapped[int] = mapped_column(ForeignKey(CatalogueObject.id), primary_key=True)
    input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id))


class ResultSummary(Base):
    __tablename__ = "pynbodyext_database_result_summaries"
    version_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id), index=True)
    calculator_hash: Mapped[str] = mapped_column(String(64))
    ref_json: Mapped[str] = mapped_column(Text)
    summary_json: Mapped[str] = mapped_column(Text)


class RecipeOutput(Base):
    """One declared output per recipe and its ordered scopes and dependency occurrences."""

    __tablename__ = "pynbodyext_database_recipe_outputs"
    recipe_hash: Mapped[str] = mapped_column(ForeignKey(Recipe.hash), primary_key=True)
    path_json: Mapped[str] = mapped_column(Text, primary_key=True)
    ordinal: Mapped[int]
    leaf: Mapped[bool]
    declaration_json: Mapped[str] = mapped_column(Text)


class DatabaseNamespace(Base):
    __tablename__ = "pynbodyext_database_namespace"
    id: Mapped[int] = mapped_column(primary_key=True)
    uuid: Mapped[str] = mapped_column(String(36))


class StudyDefinitionRow(Base):
    __tablename__ = "pynbodyext_database_study_definitions"
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    definition_json: Mapped[str] = mapped_column(Text)


class StudyName(Base):
    __tablename__ = "pynbodyext_database_study_names"
    name: Mapped[str] = mapped_column(Text, primary_key=True)
    digest: Mapped[str] = mapped_column(ForeignKey(StudyDefinitionRow.digest))
    created_at: Mapped[float] = mapped_column()


class TreeVersion(Base):
    """One immutable import in the project's namespace."""

    __tablename__ = "pynbodyext_database_trees"
    __table_args__ = (UniqueConstraint("project", "name", "revision"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    revision: Mapped[str] = mapped_column(Text)
    source: Mapped[str | None] = mapped_column(Text)
    root_subhalo_id: Mapped[int | None] = mapped_column(INT64)


class TreeCatalogue(Base):
    """A snapshot-local SubfindID is meaningful inside one catalogue revision."""

    __tablename__ = "pynbodyext_database_tree_catalogues"
    __table_args__ = (UniqueConstraint("version_id", "catalogue_id"),)

    version_id: Mapped[int] = mapped_column(ForeignKey(TreeVersion.id), primary_key=True)
    snap_num: Mapped[int] = mapped_column(INT64, primary_key=True)
    catalogue_id: Mapped[int] = mapped_column(ForeignKey(Catalogue.id))


class TreeNode(Base):
    """Keep the original SubLink pointers, including links outside a cutout."""

    __tablename__ = "pynbodyext_database_tree_nodes"
    __table_args__ = (UniqueConstraint("version_id", "snap_num", "subfind_id"),)

    version_id: Mapped[int] = mapped_column(ForeignKey(TreeVersion.id), primary_key=True)
    subhalo_id: Mapped[int] = mapped_column(INT64, primary_key=True)
    snap_num: Mapped[int] = mapped_column(INT64)
    subfind_id: Mapped[int] = mapped_column(INT64)
    descendant_id: Mapped[int] = mapped_column(INT64)
    first_progenitor_id: Mapped[int] = mapped_column(INT64)
    tree_id: Mapped[int | None] = mapped_column(INT64)
    next_progenitor_id: Mapped[int | None] = mapped_column(INT64)
