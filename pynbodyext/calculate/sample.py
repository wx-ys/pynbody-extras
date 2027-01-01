"""Sample tables: many objects × many calculators, keyed by signature.

A :class:`SampleTable` is the shape a statistical study takes — one row per
galaxy (or halo, or snapshot), one column per measured quantity::

    table = SampleTable(
        {"r_e": ParamContain().filter(Sphere("30 kpc") & FamilyFilter("star")), "m_star": ParamSum("mass")},
        store=SQLAlchemyResultStore("sqlite:///results.sqlite"),
    )
    table.compute(halos)  # each value computed once, then read back from the store
    big = table.where(lambda row: row["m_star"] > 1e10)
    big.column("r_e")  # a numpy array, ready for statistics
    table.to_dataframe()  # pandas; .to_parquet() / .to_hdf() from there
    table.save("sample.json")  # lossless: values with units, and every column's signature

Each column is identified by its calculator's **signature key** (the full hash), and
each row by the object's **simulation identity**
(:func:`~pynbodyext.calculate.runtime.sim_identity.snapshot_identity` by
default).  Those are exactly the two halves of a result-store key, so with a store
every cell is a store entry: rerunning a study, adding a column, or adding objects
only computes what is missing.  The table's :class:`SignatureCatalog` maps each
key back to its calculator and expression, so a saved table says precisely what
each column is.

Cells are computed column by column, each as its own run; dependencies two
columns share are not shared between their runs.
"""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Sized
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.calculate.display import InfoView
from pynbodyext.calculate.interfaces import is_calculator_node, is_stable_sim_identity
from pynbodyext.calculate.result._columns import project_column
from pynbodyext.calculate.runtime.sim_identity import (
    SimIdentityProvider,
    _effective_identity,
    _pinned_provider,
    snapshot_identity,
)
from pynbodyext.calculate.store.base import RecordRef
from pynbodyext.calculate.store.catalog import SignatureCatalog
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.calculate.store.identity import sim_identity_key

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

__all__ = ["SAMPLE_SCHEMA", "SampleRow", "SampleTable"]

#: Discriminator of the sample table's JSON file format.
SAMPLE_SCHEMA = "pynbodyext.sample.table/v2"


_ERROR_POLICIES = ("raise", "record")


@dataclass(slots=True)
class SampleRow:
    """Store measured values for one identified sample object.

    Attributes
    ----------
    name : str
        Object label used by the sample.
    identity : tuple[Any, ...]
        Simulation identity associated with the row.
    values : dict[str, Any]
        Measured values by label, with None also used for failed attempts.
    errors : dict[str, str]
        Error descriptions by failed column.
    refs : dict[str, RecordRef]
        Stored result references where available.

    Notes
    -----
    A label absent from ``values`` has no measurement. Check ``errors`` to distinguish
    a failed attempt from a measured None. A stored reference pins the corresponding
    version so later updates need not change an earlier comparison.

    Examples
    --------
    >>> from pynbodyext.calculate.sample import SampleRow
    >>> row = SampleRow("a", ("snapshot", 1), {"count": 4})
    >>> assert row.values["count"] == 4
    """

    name: str
    identity: tuple[Any, ...]
    values: dict[str, Any] = field(default_factory=dict)
    #: ``label -> "ErrorType: message"`` for failed attempts, including raised errors.
    errors: dict[str, str] = field(default_factory=dict)
    #: Column label -> actual saved version, paired with the table's backend.
    refs: dict[str, RecordRef] = field(default_factory=dict)

    def __getitem__(self, label: str) -> Any:
        """Return the sample's value for a column label or None if the label is absent."""
        return self.values.get(label)

    def _is_missing(self, label: str) -> bool:
        """Leave present nulls alone unless a recorded failure explains them."""
        return label not in self.values or (self.values[label] is None and label in self.errors)

    def get(self, label: str, default: Any = None) -> Any:
        """Return the measured value, including None, or the default for an absent or failed cell."""
        return default if self._is_missing(label) else self.values[label]


def _default_name(identity: tuple[Any, ...], index: int) -> str:
    """A readable row name: ``snap_103``, ``snap_103:halo 7``, ``snap_103:subset 1a2b3c4d``."""
    if not is_stable_sim_identity(identity) or len(identity) < 2:
        return f"object {index}"
    if len(identity) >= 7 and identity[1] == "pynbodyext.logical-snapshot/v1":
        # Escape literal IDs and retain revision/loader distinctions in labels.
        base = json.dumps(identity[2:7], ensure_ascii=False, separators=(",", ":"))
        suffix = identity[7:]
    else:
        base = os.path.basename(str(identity[1])) or str(identity[1])
        suffix = identity[2:]
    if len(suffix) >= 2 and suffix[0] == "halo":
        return f"{base}:halo {suffix[1]}"
    if len(suffix) >= 2 and suffix[0] == "subset":
        family = suffix[1] if len(suffix) == 3 else None
        return f"{base}:{family or 'subset'} {str(suffix[-1])[:8]}"
    return base


def _scalar(value: Any) -> Any:
    """A one-element array as a Python number; anything else unchanged."""
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.reshape(()).item()
    if isinstance(value, np.generic):
        return value.item()
    return value


class SampleTable(InfoView):
    """Objects (rows) × calculators (columns), every cell keyed for a result store.

    Parameters
    ----------
    columns : mapping of str to calculator, optional
        Column labels and the calculators that compute them.
    store : ResultStore, optional
        Where cells are looked up before computing and written after.  Without
        one, every :meth:`compute` computes.
    store_name : str, optional
        Caller-supplied backend label, retained with exported references. It does
        not locate or automatically bind a backend when loading a table.
    sim_identity : SimIdentityProvider, optional
        How an object becomes a row identity; defaults to
        :func:`~pynbodyext.calculate.runtime.sim_identity.snapshot_identity`.
    catalog : SignatureCatalog, optional
        Catalog to record the columns in (a new one by default).

    Notes
    -----
    Rows are keyed by typed simulation identity and columns by calculator signature
    through the catalogue. Repeated display labels cannot distinguish inputs. Use
    identities for alignment across tables, especially when comparing measurements from
    different snapshots.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate import SampleTable
    >>> table = SampleTable({"mass": calc}).compute([sim], names=["box"])
    >>> assert table.rows[0].name == "box" and float(table.column("mass")[0]) == 6
    """

    def __init__(
        self,
        columns: Mapping[str, Any] | None = None,
        *,
        store: Any = None,
        store_name: str | None = None,
        sim_identity: SimIdentityProvider | None = None,
        catalog: SignatureCatalog | None = None,
    ) -> None:
        self.store = store
        self.store_name = store_name
        self.sim_identity: SimIdentityProvider = sim_identity or snapshot_identity
        self.catalog = catalog if catalog is not None else SignatureCatalog()
        #: column label -> signature key
        self._columns: dict[str, str] = {}
        #: signature key -> live calculator (None for a column loaded without one)
        self._calculators: dict[str, Any] = {}
        self._rows: dict[str, SampleRow] = {}
        for label, calculator in (columns or {}).items():
            self.add_column(label, calculator)

    # ------------------------------------------------------------------
    # Columns
    # ------------------------------------------------------------------

    def add_column(self, label: str, calculator: Any) -> str:
        """Add a column; return its signature key.

        Existing rows get no value for it until :meth:`compute` (or
        :meth:`fill_from_store`) runs.  With a persistent store, a calculator whose
        signature is not stable is computed but never stored, and a warning says so.
        """
        if not isinstance(label, str) or not label:
            raise ValueError("a column label must be a non-empty string")
        if label in self._columns:
            raise ValueError(f"column {label!r} already exists")
        if not is_calculator_node(calculator):
            raise TypeError(f"column {label!r}: expected a calculator, got {type(calculator)!r}")
        signature = calculator._checked_signature()
        key = self.catalog.add(signature, label=label)
        if self._persistent() and not signature.stable:
            warnings.warn(
                f"column {label!r} has a session-specific signature; its values will not be stored",
                UserWarning,
                stacklevel=2,
            )
        self._columns[label] = key
        self._calculators[key] = calculator
        return key

    @property
    def columns(self) -> list[str]:
        """Column labels, in the order they were added."""
        return list(self._columns)

    def key(self, label: str) -> str:
        """The signature key of column *label*."""
        return self._columns[label]

    def calculator(self, label: str) -> Any:
        """The calculator of column *label* (rebuilt from the catalog for a loaded table)."""
        key = self._columns[label]
        calculator = self._calculators.get(key)
        if calculator is None:
            calculator = self.catalog.calculator(key)
            self._calculators[key] = calculator
        return calculator

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------

    @property
    def rows(self) -> list[SampleRow]:
        """Rows, in the order objects were first added."""
        return list(self._rows.values())

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Any:
        """Iterate over sample rows in table order."""
        return iter(self._rows.values())

    def row(self, name: str) -> SampleRow:
        """Return the sample row called *name*.

        Duplicate display names make this lookup ambiguous.
        """
        matches = [row for row in self._rows.values() if row.name == name]
        if len(matches) > 1:
            raise ValueError(f"ambiguous row name {name!r}; select a row by its identity from table.rows")
        if matches:
            return matches[0]
        raise KeyError(f"no row named {name!r}")

    def _persistent(self) -> bool:
        return self.store is not None and bool(getattr(self.store, "persistent", True))

    def _store_for(self, identity: tuple[Any, ...]) -> Any:
        """The store to use for one row: none for a session identity in a persistent store."""
        if self._persistent() and not is_stable_sim_identity(identity):
            return None
        return self.store

    def add(self, obj: Any, *, name: str | None = None, reuse: bool = True, errors: str = "raise") -> SampleRow:
        """Compute every column for one object and add (or update) its row.

        Each cell keeps the returned result's pinned ``store_ref``, when present.
        A failed run clears the old value and reference and records the error
        before raising or continuing, even when the calculator collects errors.
        Success without persistence also clears any old reference.
        """
        if errors not in _ERROR_POLICIES:
            raise ValueError(f"errors must be one of {_ERROR_POLICIES}, got {errors!r}")
        identity = _effective_identity(obj, self.sim_identity)
        provider = _pinned_provider(obj, identity, self.sim_identity)
        identity_key = sim_identity_key(identity)
        row = self._rows.get(identity_key)
        if row is None:
            row = SampleRow(name or _default_name(identity, len(self._rows)), identity)
            self._rows[identity_key] = row
        elif name is not None:
            row.name = name
        store = self._store_for(identity)
        for label in self._columns:
            calculator = self.calculator(label)
            # Retrying a cell invalidates its previous receipt even if the run
            # raises, or succeeds without writing to a store.
            row.refs.pop(label, None)
            try:
                result = calculator.run(obj, store=store, sim_identity=provider, reuse=reuse)
                result.raise_if_errors()
            except Exception as exc:
                row.values[label] = None
                row.errors[label] = f"{type(exc).__name__}: {exc}"
                if errors == "raise":
                    raise
                continue
            row.values[label] = result.value
            row.errors.pop(label, None)
            if result.store_ref is not None:
                row.refs[label] = result.store_ref
        return row

    def compute(
        self, objects: Iterable[Any], *, names: Iterable[str] | None = None, reuse: bool = True, errors: str = "raise"
    ) -> SampleTable:
        """Add every object in *objects* (see :meth:`add`) and return the table.

        With a persistent store, objects whose identity is session-only (no file,
        or transformed outside the calculator) are computed but not stored; one
        warning counts them. Supplied names must match the number of objects.
        An unsized object iterable is buffered to check this before computing.
        """
        if errors not in _ERROR_POLICIES:
            raise ValueError(f"errors must be one of {_ERROR_POLICIES}, got {errors!r}")
        name_list = list(names) if names is not None else None
        if name_list is not None:
            if not isinstance(objects, Sized):
                objects = list(islice(objects, len(name_list) + 1))
            if len(objects) != len(name_list):
                raise ValueError("names and objects must have the same length")
        session_only = 0
        for index, obj in enumerate(objects):
            name = name_list[index] if name_list is not None else None
            with warnings.catch_warnings():
                # One summary below instead of one engine warning per cell.
                warnings.filterwarnings("ignore", message=r"result of .* was not stored", category=UserWarning)
                row = self.add(obj, name=name, reuse=reuse, errors=errors)
            if self._persistent() and not is_stable_sim_identity(row.identity):
                session_only += 1
        if session_only:
            warnings.warn(
                f"{session_only} object(s) have a session-only identity; their values were computed but not stored",
                UserWarning,
                stacklevel=2,
            )
        return self

    def fill_from_store(self) -> SampleTable:
        """Fill absent or failed cells from the store while preserving measured nulls and pinned versions."""
        if self.store is None:
            raise ValueError("this table has no store to read from")
        for row in self._rows.values():
            for label, key in self._columns.items():
                if not row._is_missing(label):
                    continue
                signature = self.catalog[key]
                try:
                    hit = self.store.get(sim_signature=row.identity, calculator_signature=signature)
                except Exception:
                    row.refs.pop(label, None)
                    raise
                if hit is not None:
                    row.values[label] = hit.value
                    row.errors.pop(label, None)
                    row.refs.pop(label, None)
                    if hit.store_ref is not None:
                        row.refs[label] = hit.store_ref
        return self

    @classmethod
    def from_store(
        cls,
        store: Any,
        columns: Mapping[str, Any],
        *,
        store_name: str | None = None,
        identities: Iterable[tuple[Any, ...]] | None = None,
        sim_identity: SimIdentityProvider | None = None,
    ) -> SampleTable:
        """Assemble a table from stored results only — nothing is computed.

        Rows are *identities* (default: every simulation identity the store holds a
        result for). Use :meth:`missing` to distinguish a store miss from a stored ``None``.
        """
        table = cls(columns, store=store, store_name=store_name, sim_identity=sim_identity)
        for index, given in enumerate(identities if identities is not None else store.sim_signatures()):
            identity = tuple(given)
            table._rows.setdefault(sim_identity_key(identity), SampleRow(_default_name(identity, index), identity))
        return table.fill_from_store()

    # ------------------------------------------------------------------
    # Reading values
    # ------------------------------------------------------------------

    def _project(self, label: str, units: str | None = None) -> tuple[list[Any], str | None]:
        if label not in self._columns:
            raise KeyError(f"no column {label!r}")
        return project_column([row.values.get(label) for row in self._rows.values()], label, units)

    def column(self, label: str, *, units: str | None = None) -> Any:
        """The values of column *label*, one per row.

        Numeric scalars and one-element numeric arrays produce a float or complex
        array with ``nan`` for missing or masked values. Other value types produce a list.
        Supply a target such as ``units="Msol"`` for measurements with mixed units.
        """
        projected, _ = self._project(label, units)
        values = [_scalar(value) for value in projected]
        if all(
            v is None or (isinstance(v, (int, float, complex, np.number)) and not isinstance(v, bool)) for v in values
        ):
            inexact_types = {np.asarray(v).dtype for v in values if isinstance(v, (complex, np.inexact))}
            return np.array([np.nan if v is None else v for v in values], dtype=np.result_type(float, *inexact_types))
        return values

    def units(self, label: str) -> str | None:
        """Return the common units or raise if the column contains mixed units."""
        return self._project(label)[1]

    def missing(self) -> list[tuple[str, str]]:
        """Return ``(row name, column label)`` pairs for absent or failed cells."""
        return [(row.name, label) for row in self._rows.values() for label in self._columns if row._is_missing(label)]

    def where(self, predicate: Callable[[SampleRow], bool]) -> SampleTable:
        """A new table with the rows for which ``predicate(row)`` is true.

        ``row["m_star"]`` reads a value (``None`` when missing); the new table
        has its own row and column mappings. The measured values, catalog
        and store remain shared.
        """
        out = SampleTable(
            store=self.store, store_name=self.store_name, sim_identity=self.sim_identity, catalog=self.catalog
        )
        out._columns = dict(self._columns)
        out._calculators = dict(self._calculators)
        out._rows = {
            key: replace(row, values=row.values.copy(), refs=row.refs.copy(), errors=row.errors.copy())
            for key, row in self._rows.items()
            if predicate(row)
        }
        return out

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def column_metadata(self) -> dict[str, dict[str, Any]]:
        """What each column is: ``{label: {"key", "expression", "units"}}``."""
        return self._column_metadata({label: self.units(label) for label in self._columns})

    def _column_metadata(self, units: Mapping[str, str | None]) -> dict[str, dict[str, Any]]:
        return {
            label: {"key": key, "expression": self.catalog[key].pretty(), "units": units[label]}
            for label, key in self._columns.items()
        }

    def _records(
        self, identity: bool, units: Mapping[str, str] | None
    ) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        if "name" in self._columns or (identity and "identity" in self._columns):
            raise ValueError("Column label conflicts with exported row metadata (name or identity).")
        conversions = {} if units is None else dict(units)
        if set(conversions) - set(self._columns):
            raise KeyError("unknown column in unit conversions")
        records = []
        for row in self._rows.values():
            record: dict[str, Any] = {"name": row.name}
            if identity:
                record["identity"] = row.identity
            records.append(record)
        labels = {}
        for label in self._columns:
            projected, labels[label] = self._project(label, conversions.get(label))
            for record, value in zip(records, projected, strict=True):
                record[label] = _scalar(value)
        return records, labels

    def to_records(self, *, identity: bool = False, units: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
        """Export rows with optional per-column target units and None for masked scalar values."""
        return self._records(identity, units)[0]

    def to_dataframe(self, *, units: Mapping[str, str] | None = None) -> Any:
        """The table as a :class:`pandas.DataFrame` indexed by row name.

        Pass target units by column label to convert scalar quantities before
        export. One-element arrays become numbers (units are in the metadata). The
        column metadata, backend label, typed row identities and pinned reference
        JSON are kept in ``df.attrs["pynbodyext"]``. ``identities`` and ``refs``
        are keyed by :func:`sim_identity_key`; ``identity_keys`` gives their order
        in the frame, including rows with duplicate display names. Identities use
        :class:`ValueCodec` encoding. Save it with pandas
        (``df.to_parquet``, ``df.to_hdf``), which needs ``pyarrow`` or ``tables``.
        """
        import pandas as pd

        records, labels = self._records(False, units)
        df = pd.DataFrame.from_records(records, columns=["name", *self._columns]).set_index("name")
        codec = ValueCodec()
        df.attrs["pynbodyext"] = {
            "schema": SAMPLE_SCHEMA,
            "columns": self._column_metadata(labels),
            "store_name": self.store_name,
            "identity_keys": list(self._rows),
            "identities": {key: codec.encode(row.identity) for key, row in self._rows.items()},
            "refs": {key: {label: ref.to_json() for label, ref in row.refs.items()} for key, row in self._rows.items()},
        }
        return df

    def to_dict(self, *, codec: ValueCodec | None = None) -> dict[str, Any]:
        """A lossless JSON-compatible description: catalog, columns, identities, values."""
        codec = codec or ValueCodec()
        return {
            "schema": SAMPLE_SCHEMA,
            "store_name": self.store_name,
            "catalog": self.catalog.to_dict(),
            "columns": [{"label": label, "key": key} for label, key in self._columns.items()],
            "rows": [
                {
                    "name": row.name,
                    "identity": codec.encode(row.identity),
                    "values": {label: codec.encode(value) for label, value in row.values.items()},
                    "errors": dict(row.errors),
                    "refs": {label: ref.to_json() for label, ref in row.refs.items()},
                }
                for row in self._rows.values()
            ],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        store: Any = None,
        sim_identity: SimIdentityProvider | None = None,
        codec: ValueCodec | None = None,
    ) -> SampleTable:
        """Rebuild values and validated pinned refs without reading a backend.

        Only the current schema is accepted. Supply a store explicitly to bind
        it. The ``store_name`` field only labels the source.
        Column calculators are rebuilt on first use.
        """
        schema = data.get("schema")
        if schema != SAMPLE_SCHEMA:
            raise ValueError(f"unsupported sample table schema: {data.get('schema')!r}")
        codec = codec or ValueCodec()
        table = cls(
            store=store,
            store_name=data.get("store_name"),
            sim_identity=sim_identity,
            catalog=SignatureCatalog.from_dict(data["catalog"]),
        )
        for column in data["columns"]:
            key = table.catalog.key(column["key"])
            table._columns[column["label"]] = key
            table._calculators.setdefault(key, None)
        for item in data["rows"]:
            identity = tuple(codec.decode(item["identity"]))
            identity_key = sim_identity_key(identity)
            values = {label: codec.decode(value) for label, value in item["values"].items()}
            refs = {}
            for label, text in item.get("refs", {}).items():
                ref = RecordRef.from_json(text)
                if (
                    ref.version_id is None
                    or sim_identity_key(ref.sim_signature) != identity_key
                    or label not in table._columns
                    or ref.calculator_signature_hash != table._columns[label]
                ):
                    raise ValueError(f"reference for column {label!r} must pin the row identity and column signature")
                refs[label] = ref
            table._rows[identity_key] = SampleRow(item["name"], identity, values, dict(item.get("errors", {})), refs)
        return table

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the table (values with units, and every column's signature) as JSON."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle)

    @classmethod
    def load(
        cls, path: str | os.PathLike[str], *, store: Any = None, sim_identity: SimIdentityProvider | None = None
    ) -> SampleTable:
        """Read a table written by :meth:`save`."""
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle), store=store, sim_identity=sim_identity)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _display_title(self) -> str:
        return "SampleTable"

    def _display_rows(self) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = [
            ("rows", len(self._rows)),
            ("columns", len(self._columns)),
            ("missing cells", len(self.missing())),
            ("store", type(self.store).__name__ if self.store is not None else "-"),
        ]
        for label, key in self._columns.items():
            expression = self.catalog[key].pretty()
            if len(expression) > 120:
                expression = expression[:117] + "..."
            rows.append((label, f"{key[:12]}  {expression}"))
        return rows

    def __repr__(self) -> str:
        return f"SampleTable(rows={len(self._rows)}, columns={self.columns!r})"
