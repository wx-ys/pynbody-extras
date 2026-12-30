"""Read and write versioned numerical potential coefficients without Python object serialization."""

from pathlib import Path
from typing import Any

import numpy as np


def write_model(
    path: str | Path, gravity: float, components: tuple[dict[str, Any], ...], quality: bytes | None = None
) -> None:
    """Create a new array archive with one namespace per component."""
    fields = {f"c{i}_{name}": value for i, c in enumerate(components) for name, value in c.items()}
    if quality is not None:
        fields["quality"] = np.frombuffer(quality, dtype=np.uint8)
    with Path(path).open("xb") as stream:
        np.savez_compressed(
            stream, version=1 if quality is None else 2, gravity=gravity, count=len(components), **fields
        )


def read_model(path: str | Path) -> tuple[float, tuple[dict[str, Any], ...], bytes | None]:
    """Reject unknown envelopes, duplicate members, objects and missing components."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected a potential coefficient archive.")
    with archive:
        keys = set(archive.files)
        if len(keys) != len(archive.files) or not keys.issuperset({"version", "gravity", "count"}):
            raise ValueError("Invalid potential archive header.")
        for name in ("version", "count", "gravity"):
            item = archive[name]
            if item.shape or item.dtype.kind not in ("iuf" if name == "gravity" else "iu"):
                raise ValueError(f"Invalid potential archive {name}.")
        count = int(archive["count"])
        version = int(archive["version"])
        if version not in (1, 2) or not 0 < count <= len(keys) - 3:
            raise ValueError("Unsupported potential archive version or component count.")
        quality = None
        if version == 2:
            if "quality" not in keys:
                raise ValueError("Missing adaptive quality record.")
            keys.remove("quality")
            payload = archive["quality"]
            if payload.dtype != np.uint8 or payload.ndim != 1 or not payload.size:
                raise ValueError("Expected a byte vector for potential quality.")
            quality = payload.tobytes()
        components: list[dict[str, Any]] = [{} for _ in range(count)]
        for key in keys - {"version", "gravity", "count"}:
            prefix, _, field = key.partition("_")
            if not prefix.startswith("c") or not prefix[1:].isdecimal() or not field:
                raise ValueError(f"Unexpected potential archive entry {key!r}.")
            i = int(prefix[1:])
            if i >= count or prefix != f"c{i}":
                raise ValueError(f"Unexpected potential component {prefix!r}.")
            value = archive[key]
            if field not in {"coefficients", "radii", "heights"}:
                kinds = "U" if field in {"kind", "symmetry", "basis", "kernel", "method"} else "iuf"
                if value.shape or value.dtype.kind not in kinds:
                    raise ValueError(f"Invalid potential archive scalar {key!r}.")
            components[i][field] = value if value.ndim else value.item()
        return float(archive["gravity"]), tuple(components), quality
