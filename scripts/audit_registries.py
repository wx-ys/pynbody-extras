"""Inventory built-in bin and Post registrations in a clean interpreter without loading particles."""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "agent" / "registries.json"


def _parameters(factory: Any) -> dict[str, Any]:
    params = inspect.signature(factory).parameters.values()
    return {
        "required_parameters": [
            p.name for p in params if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ],
        "defaults": {p.name: p.default for p in params if p.default is not p.empty},
        "keyword_only": [p.name for p in params if p.kind == p.KEYWORD_ONLY],
        "variadic": [p.name for p in params if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)],
    }


def _return_type(factory: Any) -> str:
    """Keep unannotated, deferred and evaluated factory annotations serializable."""
    value = inspect.signature(factory).return_annotation
    if value is inspect.Signature.empty:
        return "Any"
    return value if isinstance(value, str) else inspect.formatannotation(value)


def _describe(key: str) -> dict[str, Any]:
    from pynbodyext.calculate.bins.extensions import describe

    info = describe(key)
    # Without an owner, available=True says nothing about geometry or input data.
    del info["available"]
    return info


def _columns(registry: Any) -> dict[str, Any]:
    # Public completion deliberately excludes the factory-only registrations.
    columns = {}
    for key, spec in registry.derived._specs[registry.result_type].items():
        info = _describe(key)
        del info["name"]
        columns[key] = {
            **info,
            "hidden": spec.hidden,
            "scope": spec.scope,
            "has_condition": spec.condition is not None,
            "module": spec.provider or spec.func.__module__,
        }
    return columns


def _statistics(registry: Any) -> dict[str, Any]:
    from pynbodyext.util.rays import PROJECTION_ALIASES

    stats = {}
    for token in registry.stat.keys():
        stat = registry.stat.get(token)
        try:
            stat.validate_weight(True)
            weighted = True
        except ValueError:
            weighted = False
        canonical = registry.pipeline.canonical_stat(stat)
        candidates = {*PROJECTION_ALIASES, canonical} - {token}
        stats[token] = {
            "canonical": canonical,
            "aliases": sorted(alias for alias in candidates if type(registry.stat.get(alias)) is type(stat)),
            "version": stat.version,
            "weighted": weighted,
            **registry.pipeline.percentile_info(stat),
        }
    return stats


def _posts() -> dict[str, Any]:
    from pynbodyext.calculate import PeakBar, Post, ProfilePost
    from pynbodyext.calculate.bins.extensions import query_name

    # Post.available() uses short names, so e.g. image.smooth would collide with volume.smooth.
    posts = {}
    for operation_id, cls in Post.qualified().items():
        info = _parameters(cls)
        info.update(version=cls.version, implementation=f"{cls.__module__}.{cls.__qualname__}")
        if issubclass(cls, ProfilePost):
            info["axis"] = [cls.axis] if isinstance(cls.axis, str) else cls.axis
        if hasattr(cls, "requires"):
            info["requires"] = None
            if not info["required_parameters"]:
                operation: Any = cls()
                info["requires"] = [query_name(k) for k in operation.requires]
        if cls is PeakBar:
            info["pattern_speed_requires"] = PeakBar(pattern_speed=True).requires
        posts[operation_id] = info
    return posts


def _image_views() -> dict[str, Any]:
    """Expose the public image receivers, including the dynamically installed Post view."""
    from pynbodyext.calculate import ImagePost
    from pynbodyext.imaging.image import ImageData

    views: dict[str, dict[str, Any]] = {}
    for name, view in ImageData.views().items():
        public = {k: v for k, v in vars(view).items() if not k.startswith("_")}
        views[name] = {
            "module": view.__module__,
            "methods": sorted(k for k, v in public.items() if inspect.isfunction(v)),
            "properties": sorted(k for k, v in public.items() if isinstance(v, property)),
        }
    if "post" in views:
        views["post"]["operations"] = {k: op.operation_id for k, op in ImagePost.available().items()}
    return views


def inventory() -> dict[str, Any]:
    import pynbodyext
    from pynbodyext import _assembly
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY as registry
    from pynbodyext.calculate.bins.science import ScienceQueries

    # A release inventory includes every trusted category, independently
    # of which calculation (if any) first used the package.
    _assembly.ensure_posts()
    _assembly.ensure("bin_derived")
    _assembly.ensure("properties")
    _assembly.ensure("postprocessors")
    pipeline = registry.pipeline
    tables = {
        "derived": _columns(registry),
        "statistics": _statistics(registry),
        "transforms": {key: {"version": pipeline.versions.get(key, 0)} for key in pipeline.transform_keys()},
        "posts": _posts(),
        "image_views": _image_views(),
        "query_factories": {
            key: {**_parameters(fn), "module": fn.__module__, "returns": _return_type(fn)}
            for key, fn in inspect.getmembers(ScienceQueries, inspect.isfunction)
            if not key.startswith("_")
        },
    }
    axes = {
        "algorithms": sorted(registry.algorithms),
        "measure_types": sorted(registry.measure_types),
        "measures": sorted(registry.measures),
        "properties": sorted(registry.axis_properties),
    }
    counts = {name: len(table) for name, table in tables.items()}
    counts.update({f"axis_{name}": len(table) for name, table in axes.items()})
    counts["listed"] = len(registry.derived_keys())
    counts["hidden"] = counts["derived"] - counts["listed"]
    return {
        "schema_version": 1,
        "package_version": pynbodyext.__version__,
        "counts": counts,
        "scope": [
            "Default registrations after discovering all package providers. No external plugins or data.",
            "Hidden columns support factories. Use queries.names() on the intended geometry for suggestions.",
            "Dependencies are declarations. Empty lists do not guarantee that no fields or measurements are needed.",
            "Post requires lists reflect default settings. Null requires configuration. Missing means no declaration.",
            "Implementation names identify source, not necessarily public imports. Version 0 preserves built-in keys.",
        ],
        "syntax": {
            "pipeline": "field[.transform...].statistic[@weight]",
            "density": "density or field[.transform...][.sum].density",
            "statistics": "Example tokens for case-insensitive matchers. p and icdf accept decimal levels from 0 to 100.",
            "examples": {key: _describe(key) for key in ("v.abs.icdf84.5@mass", "v.mean@w.density", "count.density")},
        },
        "axes": axes,
        **tables,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the committed inventory is missing or stale.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    data = inventory()
    content = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != content:
            parser.error("docs/agent/registries.json is stale. Run python scripts/audit_registries.py")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(content, encoding="utf-8", newline="\n")
    print(json.dumps(data["counts"], sort_keys=True))


if __name__ == "__main__":
    # Ignore user paths and load pynbody's UTF-8 configuration even on legacy Windows locales.
    if not (sys.flags.isolated and sys.flags.utf8_mode):
        raise SystemExit(subprocess.call([sys.executable, "-I", "-X", "utf8", __file__, *sys.argv[1:]]))
    main()
