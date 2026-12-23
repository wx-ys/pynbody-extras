"""Relational metadata only; scientific values remain in ResultStore."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from pynbodyext.sql.types import INT64


class Base(DeclarativeBase):
    """Provide shared SQLAlchemy metadata for the analysis repository.

    Use the repository to manage tables. Importing this mapping layer requires SQLAlchemy.

    Examples
    --------
    Inspect mapped tables without opening a connection.

    >>> from pynbodyext.orm import Base, Simulation
    >>> assert Simulation.__table__.metadata is Base.metadata
    """


class Simulation(Base):
    """Identify one simulation within its project.

    Attributes
    ----------
    project_id : str
        Project namespace for the simulation.
    logical_id : str
        Provider's simulation identifier, distinct from the database key.
    timesteps : list
        Related epochs, each scoped by this simulation.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    The logical simulation ID is unique within its project. Preserve both identifiers
    when comparing objects across repositories because the local database primary key is
    assigned independently.

    Examples
    --------
    >>> from pynbodyext.orm import Simulation, Timestep
    >>> sim = Simulation(project_id="local", logical_id="box")
    >>> epoch = Timestep(simulation=sim, logical_id="099")
    >>> assert sim.timesteps == [epoch] and epoch.simulation.project_id == "local"
    """
    __tablename__ = "pynbodyext_orm_simulations"
    __table_args__ = (UniqueConstraint("project_id", "logical_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text)
    logical_id: Mapped[str] = mapped_column(Text)
    timesteps: Mapped[list[Timestep]] = relationship(back_populates="simulation")


class Timestep(Base):
    """Identify a provider epoch within one registered simulation.

    Attributes
    ----------
    simulation : Simulation
        Owner of the logical timestep identifier.
    logical_id : str
        Provider's timestep identifier.
    inputs : list
        Inputs associated with this epoch.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    The logical epoch ID is scoped by the simulation. Several inputs or revisions can
    correspond to that epoch. Obtain physical time from the simulation metadata before
    estimating rates between timesteps.

    Examples
    --------
    >>> from pynbodyext.orm import Timestep, DataObject
    >>> epoch = Timestep(logical_id="099")
    >>> root = DataObject(timestep=epoch, kind="snapshot")
    >>> assert epoch.inputs == [root] and root.timestep.logical_id == "099"
    """
    __tablename__ = "pynbodyext_orm_timesteps"
    __table_args__ = (UniqueConstraint("simulation_id", "logical_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    simulation_id: Mapped[int] = mapped_column(ForeignKey(Simulation.id, ondelete="RESTRICT"), index=True)
    logical_id: Mapped[str] = mapped_column(Text)
    simulation: Mapped[Simulation] = relationship(back_populates="timesteps")
    inputs: Mapped[list[DataObject]] = relationship(back_populates="timestep")


class DataObject(Base):
    """Associate a typed input identity with a snapshot or particle view.

    Attributes
    ----------
    identity_key : str
        Canonical key used for exact identity comparisons.
    identity_json : str
        Serialized logical or stable path identity.
    parent : DataObject or None
        Root relationship for a materialized view.
    locations : list
        Recorded locations. A URI alone need not identify one revision.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    The canonical identity can include a revision, loader and particle subset. A view
    links to its root, so sharing the same timestep does not imply identical particles. A
    stable path identity can also exist without a logical timestep.

    Examples
    --------
    Inspect a root and its selected view as transient, uncommitted rows.

    >>> from pynbodyext.orm import DataObject
    >>> root = DataObject(kind="snapshot")
    >>> child = DataObject(kind="subset", parent=root)
    >>> assert child.parent is root and child in root.children
    """
    __tablename__ = "pynbodyext_orm_data_objects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestep_id: Mapped[int | None] = mapped_column(ForeignKey(Timestep.id, ondelete="RESTRICT"), index=True)
    identity_key: Mapped[str] = mapped_column(Text, unique=True)
    identity_json: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(16))
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("pynbodyext_orm_data_objects.id", ondelete="RESTRICT"))
    timestep: Mapped[Timestep | None] = relationship(back_populates="inputs")
    parent: Mapped[DataObject | None] = relationship(back_populates="children", remote_side=lambda: DataObject.id)
    children: Mapped[list[DataObject]] = relationship(back_populates="parent")
    locations: Mapped[list[DataLocation]] = relationship(back_populates="data_object")
    runs: Mapped[list[Run]] = relationship(back_populates="input")

    @property
    def signature(self) -> tuple[Any, ...]:
        """The stable snapshot/view signature, independent of ORM primary keys."""
        return tuple(json.loads(self.identity_json))


class DataLocation(Base):
    """Record one possible URI for a registered root input.

    Attributes
    ----------
    uri : str
        Load location metadata. Recording the URI does not read or fingerprint a snapshot.
    data_object : DataObject
        Input associated with this location.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    Multiple URIs can identify locations of one input. A URI can also be reused for
    another data revision. Compare the registered data identities when deciding whether
    two runs refer to the same snapshot.

    Examples
    --------
    A transient location records the intended path without opening it.

    >>> from pynbodyext.orm import DataObject, DataLocation
    >>> root = DataObject(kind="snapshot")
    >>> location = DataLocation(uri="/data/snap_099", data_object=root)
    >>> assert root.locations == [location]
    """
    __tablename__ = "pynbodyext_orm_data_locations"
    __table_args__ = (UniqueConstraint("data_object_id", "uri"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    data_object_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id, ondelete="RESTRICT"), index=True)
    uri: Mapped[str] = mapped_column(Text)
    data_object: Mapped[DataObject] = relationship(back_populates="locations")


class Catalogue(Base):
    """Describe one revision of a halo finder catalogue on a root input.

    Attributes
    ----------
    root_input : DataObject
        Validated root associated with the catalogue.
    catalogue_id, finder : str
        Scientific catalogue identifier and finder.
    revision : str or None
        Catalogue revision, independent of the snapshot revision.
    loader_id : str
        Identity of the catalogue loader.
    objects : list
        Associated halo and subhalo descriptors.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    The catalogue identity combines the root input with the provider's catalogue
    identifier, finder, revision and loader ID. A missing revision is an identity value
    in its own right. Different finder revisions may assign different objects to the same
    halo number.

    Examples
    --------
    >>> from pynbodyext.orm import Catalogue, DataObject
    >>> root = DataObject(kind="snapshot")
    >>> catalogue = Catalogue(root_input=root, finder="subfind", revision="1")
    >>> assert catalogue.root_input is root and catalogue.revision == "1"
    """
    __tablename__ = "pynbodyext_orm_catalogues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    root_input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id, ondelete="RESTRICT"), index=True)
    identity_key: Mapped[str] = mapped_column(Text, unique=True)
    catalogue_id: Mapped[str] = mapped_column(Text)
    finder: Mapped[str] = mapped_column(Text)
    revision: Mapped[str | None] = mapped_column(Text)
    loader_id: Mapped[str] = mapped_column(Text)
    root_input: Mapped[DataObject] = relationship()
    objects: Mapped[list[CatalogueObject]] = relationship(back_populates="catalogue")


class CatalogueObject(Base):
    """Associate a typed halo or subhalo identifier with one catalogue.

    Attributes
    ----------
    catalogue : Catalogue
        Owner that scopes the object identity.
    kind : str
        Halo or subhalo classification.
    typed_object_key : str
        Canonical key distinguishing, for example, integer and string identifiers.
    host : CatalogueObject or None
        Optional host halo in the same catalogue. This link does not establish particle membership.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    Uniqueness is scoped to the catalogue, object kind and typed key. An integer and its
    string representation identify different records. A subhalo may refer to a host in
    the same catalogue. Cross-catalogue matches require separate evidence.

    Examples
    --------
    >>> from pynbodyext.orm import Catalogue, CatalogueObject
    >>> cat = Catalogue(finder="subfind", revision="1")
    >>> halo = CatalogueObject(catalogue=cat, kind="halo")
    >>> small = CatalogueObject(catalogue=cat, kind="subhalo", host=halo)
    >>> assert small in halo.subhalos and len(cat.objects) == 2
    """
    __tablename__ = "pynbodyext_orm_catalogue_objects"
    __table_args__ = (
        UniqueConstraint("catalogue_fk", "kind", "typed_object_key"),
        CheckConstraint("kind IN ('halo', 'subhalo')"),
        CheckConstraint("host_id IS NULL OR kind = 'subhalo'"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    catalogue_fk: Mapped[int] = mapped_column(ForeignKey(Catalogue.id, ondelete="RESTRICT"), index=True)
    kind: Mapped[str] = mapped_column(String(16))
    typed_object_key: Mapped[str] = mapped_column(Text)
    host_id: Mapped[int | None] = mapped_column(
        ForeignKey("pynbodyext_orm_catalogue_objects.id", ondelete="RESTRICT"), index=True
    )
    catalogue: Mapped[Catalogue] = relationship(back_populates="objects")
    host: Mapped[CatalogueObject | None] = relationship(
        back_populates="subhalos", remote_side=lambda: CatalogueObject.id
    )
    subhalos: Mapped[list[CatalogueObject]] = relationship(back_populates="host")


class Selection(Base):
    """Store the root-relative definition used to reproduce a particle view.

    Attributes
    ----------
    root_input, view_input : DataObject
        Untransformed input and materialized particle view.
    definition_json : str
        Serialized indices, family or reconstructible filter definition.
    expected_count : int
        Expected particle count of the root before selection.
    descriptor_key : str
        Canonical descriptor that distinguishes different definitions of the same view.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    Replay starts at the registered root and validates its particle count before applying
    the stored definition. Index selections depend on root ordering, so equal counts
    across snapshots cannot establish equivalent membership.

    Examples
    --------
    >>> from pynbodyext.orm import Selection, SelectionSpec
    >>> spec = SelectionSpec.indices([2, 0, 2])
    >>> row = Selection(definition_json=spec.to_json(), expected_count=3)
    >>> assert SelectionSpec.from_json(row.definition_json) == spec
    """
    __tablename__ = "pynbodyext_orm_selections"
    __table_args__ = (CheckConstraint("expected_count >= 0"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    root_input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id, ondelete="RESTRICT"), index=True)
    view_input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id, ondelete="RESTRICT"), index=True)
    schema: Mapped[str] = mapped_column(Text)
    definition_json: Mapped[str] = mapped_column(Text)
    expected_count: Mapped[int] = mapped_column(INT64)
    descriptor_key: Mapped[str] = mapped_column(String(64), unique=True)
    root_input: Mapped[DataObject] = relationship(foreign_keys=[root_input_id])
    view_input: Mapped[DataObject] = relationship(foreign_keys=[view_input_id])


class Recipe(Base):
    """Identify an executable calculator graph by its stable signature.

    Attributes
    ----------
    hash : str
        Full CalculatorSignature hash used for lookup.
    signature_text : str
        Serialized graph, including its parameter and dependency definitions.
    runs : list
        Invocations recorded separately, including cache hits.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    The signature captures the calculator graph and settings across runs. A repeated
    recipe can be applied to different inputs. Include the input identity when comparing
    stored results because the recipe alone cannot identify the measured system.

    Examples
    --------
    >>> from pynbodyext.orm import Recipe
    >>> from pynbodyext.properties import ParamSum
    >>> sig = ParamSum("mass").to_signature()
    >>> recipe = Recipe(hash=sig.hash, signature_text=sig.to_json(full=True))
    >>> assert recipe.hash == sig.hash and "mass" in recipe.signature_text
    """
    __tablename__ = "pynbodyext_orm_recipes"

    hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    signature_text: Mapped[str] = mapped_column(Text)
    runs: Mapped[list[Run]] = relationship(back_populates="recipe")


class Run(Base):
    """Track one attempted calculation, including reuse and failure.

    Attributes
    ----------
    input : DataObject
        Input associated with this invocation.
    recipe : Recipe
        Stable calculation definition.
    status : str
        Running, succeeded or failed. A retry creates another run.
    reused : bool or None
        Whether this call reused a result, when known.
    execution_context : dict or None
        Invocation environment, which may differ from that of a cached payload.
    result_link : ResultLink or None
        Pinned output if the association succeeded.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    The repository records a separate invocation even when an existing value is reused.
    After an interruption, check the persisted status and exact result receipt before
    recovery. A candidate result at the same store key alone cannot prove which version
    the run produced.

    Examples
    --------
    Construct transient metadata to inspect a failed attempt without a database.

    >>> from pynbodyext.orm import Run, DataObject
    >>> root = DataObject(kind="snapshot")
    >>> attempt = Run(input=root, status="failed", error_type="ValueError")
    >>> assert root.runs == [attempt] and attempt.result_link is None
    """
    __tablename__ = "pynbodyext_orm_runs"
    __table_args__ = (
        CheckConstraint("status IN ('running', 'succeeded', 'failed')"),
        CheckConstraint(
            "(status = 'running' AND finished_at IS NULL) OR (status != 'running' AND finished_at IS NOT NULL)"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    input_id: Mapped[int] = mapped_column(ForeignKey(DataObject.id, ondelete="RESTRICT"), index=True)
    input_location_id: Mapped[int | None] = mapped_column(ForeignKey(DataLocation.id, ondelete="RESTRICT"), index=True)
    selection_id: Mapped[int | None] = mapped_column(ForeignKey(Selection.id, ondelete="RESTRICT"), index=True)
    recipe_hash: Mapped[str] = mapped_column(ForeignKey(Recipe.hash, ondelete="RESTRICT"), index=True)
    store_name: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), index=True)
    started_at: Mapped[float] = mapped_column(Float)
    finished_at: Mapped[float | None] = mapped_column(Float)
    reused: Mapped[bool | None] = mapped_column(Boolean)
    error_type: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    _execution_context_json: Mapped[str] = mapped_column("execution_context", Text)
    input: Mapped[DataObject] = relationship(back_populates="runs")
    input_location: Mapped[DataLocation | None] = relationship()
    selection: Mapped[Selection | None] = relationship()
    recipe: Mapped[Recipe] = relationship(back_populates="runs")
    result_link: Mapped[ResultLink | None] = relationship(back_populates="run", uselist=False)

    @property
    def execution_context(self) -> dict[str, Any]:
        """A fresh copy of the immutable invocation snapshot committed at begin."""
        return dict(json.loads(self._execution_context_json))


class ResultLink(Base):
    """Pin a run to an immutable output version held by a result store.

    Attributes
    ----------
    run : Run
        Owning invocation and its named result store.
    ref_json : str
        Serialized RecordRef for the exact result version.
    store_schema : str
        Store schema for interpreting the receipt.

    See Also
    --------
    AnalysisRepository : Register and query metadata through repository transactions.

    Notes
    -----
    The receipt points to the exact stored version used by one successful invocation. A
    later refresh changes the current version independently. Recover the historical value
    through the run's named store and verify the pinned receipt.

    Examples
    --------
    Inspect the pinned version in a detached association.

    >>> from pynbodyext.orm import ResultLink
    >>> from pynbodyext.calculate import RecordRef
    >>> ref = RecordRef(("sim", "box"), "a" * 64, version_id="v2")
    >>> link = ResultLink(run_id="r1", ref_json=ref.to_json())
    >>> assert RecordRef.from_json(link.ref_json).version_id == "v2"
    """
    __tablename__ = "pynbodyext_orm_result_links"

    run_id: Mapped[str] = mapped_column(ForeignKey(Run.id, ondelete="RESTRICT"), primary_key=True)
    ref_json: Mapped[str] = mapped_column(Text)
    store_schema: Mapped[str] = mapped_column(Text)
    run: Mapped[Run] = relationship(back_populates="result_link")
