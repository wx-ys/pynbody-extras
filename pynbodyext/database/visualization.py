"""Compact field descriptions and payload-free discovery of saved observations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import select

from pynbodyext.calculate.bins.extensions import _query_literal
from pynbodyext.calculate.bins.observations import Observation
from pynbodyext.calculate.bins.volumes import VolumeData
from pynbodyext.calculate.bins.voronoi import VoronoiData
from pynbodyext.calculate.result.signature import _pipeline_output_values
from pynbodyext.calculate.store.base import RecordRef
from pynbodyext.calculate.store.identity import sim_identity_key
from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.orm.loading import parse_input_identity
from pynbodyext.orm.models import DataObject

from ._query_batch import matching_rows
from .models import ResultSummary, SaveOperation
from .objects import Input
from .result_queries import _Matches, _objects

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from pynbodyext.calculate.result.signature import CalculatorSignature

    from .database import Database


def _column(array: Any) -> dict[str, Any]:
    units = getattr(array, "units", None)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype if hasattr(array, "dtype") else array.data.dtype),
        "units": str(units) if units is not None else None,
    }


def _source_method(node: dict[str, Any] | None) -> str | None:
    """Read only explicit source links and the versioned BinQuery declaration."""
    while isinstance(node, dict):
        if node.get("node") == "scoped":
            node = node["base"]
            continue
        if node.get("class") == "pynbodyext.properties.VoronoiMeasurement":
            return "voronoi"
        init = node.get("init", {})
        key = init.get("key")
        if node.get("class") in ("pynbodyext.calculate.FieldJob", "pynbodyext.calculate.MapJob") and isinstance(
            key, dict
        ):
            parts = _query_literal(key)
            if (
                len(parts) == 5
                and parts[0] == "bin-query/v1"
                and parts[1] in ("deposit_density", "deposit_values", "deposit_weight", "deposit_cell_measure")
                and parts[2] == 1
            ):
                # bin-query/v1 omits parameters equal to their defaults.
                return str(dict(parts[3]).get("method", "cic"))
        node = init.get("source")
    return None


def _image_fields(images: Any) -> dict[str, Any]:
    """Images are stored in (row, column) order. Keep axis labels in that order too."""
    first = next(iter(images.values()))
    return {
        "shape": list(first.shape),
        "axes": [first.y_label, first.x_label],
        "axis_units": [str(u) if u is not None else None for u in (first.y_units, first.x_units)],
        "extent": first.extent,
        "fields": {name: _column(image) for name, image in images.items()},
    }


def _visual(value: Any, recipe: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(value, VolumeData):
        geometry = {"axes", "edges", "include_rightmost", "periodic"}
        fields = {name: _column(data) for name, data in value.items() if name not in geometry}
        return {
            "kind": "volume",
            "geometry": "cartesian",
            "method": _source_method(recipe) or "cartesian",
            "fields": fields,
            "shape": [len(edge) - 1 for edge in value.edges],
            "axes": list(value.axes),
            "axis_units": [str(edge.units) for edge in value.edges],
            "bounds": [[float(edge[0]), float(edge[-1])] for edge in value.edges],
            "periodic": bool(value.periodic),
            "include_rightmost": list(value.include_rightmost),
        }
    if isinstance(value, VoronoiData):
        return {
            "kind": "volume",
            "geometry": "voronoi",
            "method": "voronoi",
            "sites": _column(value.sites),
            "shape": [len(value.sites)],
            "axes": ["site"],
            "fields": {name: _column(data) for name, data in value.items() if name not in ("sites", "boxsize")},
            "periodic": value.boxsize is not None,
            "boxsize_kpc": value.boxsize.tolist() if value.boxsize is not None else None,
        }
    if hasattr(type(value), "_image_payload"):
        return {"kind": "image", "method": _source_method(recipe), **_image_fields({value.label or "values": value})}
    kind = getattr(type(value), "_viz_kind", None)
    frame = kind in ("render_frame_v1", "evolution_frame_v1")
    if frame or hasattr(type(value), "_multiband_payload"):
        bands = value.multiband() if frame else value
        metadata = _image_fields(bands)
        metadata.update(kind="image", method=_source_method(recipe), bands=list(bands))
        if frame:
            metadata.update(
                camera=value.camera.to_dict(),
                coverage=_column(value.coverage),
                transmittance=_column(value.transmittance),
            )
        if kind == "evolution_frame_v1":
            metadata.update(
                time_gyr=float(value.time.in_units("Gyr")),
                source_indices=[int(index) for index in value.source_indices],
                fraction=float(value.fraction),
                is_snapshot=bool(value.is_snapshot),
            )
        return metadata
    if isinstance(value, Observation):
        metadata = _image_fields(value.images or value.bands)
        metadata.update(
            kind="observation",
            geometry=value.geometry,
            method=_source_method(recipe) or value.geometry,
            camera=value.camera,
            projections=value.projections,
            transfer=value.transfer,
            bands=list(value.bands or ()),
        )
        if value.vectors:
            metadata["vectors"] = value.vectors
        if value.bands is not None:
            metadata["band_fields"] = {name: _column(band) for name, band in value.bands.items()}
            metadata["coverage"] = _column(value.coverage)
            metadata["transmittance"] = _column(value.transmittance)
            if not value.images:
                metadata["fields"] = {}
        return metadata
    return None


def summarize(value: Any, signature: CalculatorSignature) -> dict[str, Any]:
    """Summarize the root or named Pipeline leaves before any external write."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "biufc" and not hasattr(type(value), "_field_payload"):
        # Only publish this if the codec actually stores the array externally.
        masked = np.ma.isMaskedArray(value)
        return {"_array": {**_column(value.data if masked else value), "masked": masked}}

    items = []

    def visit(current: Any, recipe: dict[str, Any], path: tuple[str, ...]) -> None:
        while recipe.get("node") == "scoped":
            recipe = recipe["base"]
        if "outputs" in recipe and isinstance(current, dict):
            for key, child in _pipeline_output_values(recipe).items():
                if key in current:
                    visit(current[key], child, (*path, key))
            return
        if (metadata := _visual(current, recipe)) is not None:
            items.append({"output": list(path), "storage": "inline", **metadata})

    visit(value, signature.payload, ())
    if not items:
        return {}
    if items[0]["output"]:
        return {"viz_outputs": items}
    meta = items[0]
    fields = list(meta["fields"].values())
    return {"viz": meta, "shape": meta["shape"], "units": fields[0]["units"] or "" if len(fields) == 1 else ""}


@dataclass(frozen=True)
class VisualizationHit:
    """A named visualization output, its metadata and the exact owning result."""

    ref: SavedResultRef
    output_path: tuple[str, ...]
    metadata: dict[str, Any]
    input_key: str
    snapshot: str


class VisualizationDiscovery:
    """Find confirmed current products without decoding arrays or opening data files."""

    def __init__(self, database: Database, kind: str) -> None:
        self._db = database
        self._kind = kind

    def __iter__(self) -> Iterator[VisualizationHit]:
        """Iterate over confirmed current products of this kind without decoding their arrays."""
        return iter(self.filter())

    def filter(
        self,
        *,
        field: str | None = None,
        band: str | None = None,
        method: str | None = None,
        storage: str | None = None,
        snapshot: str | int | Input | None = None,
        objects: Any = None,
    ) -> _Matches[VisualizationHit]:
        """Filter on names, origin, storage, root snapshot or exact input handles.

        A snapshot name matches a logical timestep ID or a path's basename.
        Use an exact root handle to distinguish revisions with the same name.
        """
        db = self._db
        db._check()
        namespace = db.database_id
        inputs = _objects(db, objects)
        if isinstance(snapshot, Input):
            if snapshot._database.database_id != namespace:
                raise ValueError("snapshot belongs to another database")
            root = snapshot.key
            snapshot = None
        else:
            root = None
        hits = []
        versions = db._store.versions_table
        stmt = (
            select(
                versions.c.id,
                versions.c.version_id,
                versions.c.record_key,
                DataObject.identity_key,
                DataObject.identity_json,
                ResultSummary.ref_json,
                ResultSummary.summary_json,
            )
            .select_from(
                db._store.current_versions()
                .join(ResultSummary, versions.c.version_id == ResultSummary.version_id)
                .join(DataObject, DataObject.id == ResultSummary.input_id)
            )
            .where(
                DataObject.identity_key == versions.c.sim_signature,
                ResultSummary.calculator_hash == versions.c.calculator_signature_hash,
            )
        )
        with db._repo.session() as session:
            db._backend.begin_snapshot(session.connection())
            pending = set(session.scalars(select(SaveOperation.ref_json).where(SaveOperation.pending_receipt())))
            rows: Iterable[Any]
            if inputs is None:
                rows = session.execute(stmt.order_by(versions.c.id))
            else:
                rows = sorted(matching_rows(session, stmt, DataObject.identity_key, inputs), key=attrgetter("id"))
            for row in rows:
                summary = json.loads(row.summary_json)
                outputs = [summary["viz"]] if "viz" in summary else summary.get("viz_outputs", ())
                for meta in outputs:
                    if (
                        meta["kind"] != self._kind
                        or (field is not None and field not in meta["fields"])
                        or (band is not None and band not in meta.get("bands", ()))
                        or (method is not None and method != meta.get("method"))
                        or (storage is not None and storage != meta["storage"])
                    ):
                        continue
                    raw = RecordRef.from_json(row.ref_json)
                    if raw.version_id != row.version_id or raw.cache_key != row.record_key:
                        raise ValueError("saved visualization metadata conflicts with its receipt")
                    if not pending.isdisjoint(SaveOperation.receipt_texts(raw)):
                        continue
                    if sim_identity_key(tuple(json.loads(row.identity_json))) != row.identity_key:
                        raise ValueError("saved visualization conflicts with registered identity")
                    identity = parse_input_identity(raw.sim_signature)
                    name = identity.logical.timestep_id if identity.logical else Path(identity.root_signature[1]).name
                    if root is not None and sim_identity_key(identity.root_signature) != root:
                        continue
                    if snapshot is not None and str(snapshot) != name:
                        continue
                    hits.append(
                        VisualizationHit(
                            SavedResultRef(namespace, raw), tuple(meta["output"]), meta, row.identity_key, name
                        )
                    )
        return _Matches(hits)
