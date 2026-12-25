"""Inventory built-in bin and Post registrations in a clean interpreter without loading particles."""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "agent" / "registries.json"


def _factory_fields(owner: Any) -> set[str]:
    """Include init=False fields whose factories also run during construction."""
    if not dataclasses.is_dataclass(owner):
        return set()
    return {f.name for f in dataclasses.fields(owner) if f.default_factory is not dataclasses.MISSING}


def _default(value: Any) -> Any:
    """Retain JSON literals without invoking an opaque default's repr or callback."""
    if value is None or type(value) in (bool, int, str) or type(value) is float and math.isfinite(value):
        return value
    if type(value) is tuple:
        return tuple(_default(item) for item in value)
    return "<default>"


def _parameters(factory: Any) -> dict[str, Any]:
    params = inspect.signature(factory).parameters.values()
    factories = _factory_fields(factory)
    return {
        "required_parameters": [
            p.name for p in params if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ],
        "defaults": {
            p.name: "<factory>" if p.name in factories else _default(p.default)
            for p in params
            if p.default is not p.empty
        },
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
    from pynbodyext.calculate.bins._column_docs import factory_output

    # Public completion deliberately excludes the factory-only registrations.
    columns = {}
    for key, spec in registry.derived_definitions().items():
        info = _describe(key)
        del info["name"]
        if output := factory_output(spec.func):
            info["factory"], info["selector"] = output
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
    from pynbodyext.calculate import Post, ProfilePost
    from pynbodyext.calculate.bins.extensions import query_name

    # Post.available() uses short names, so e.g. image.smooth would collide with volume.smooth.
    posts = {}
    for operation_id, cls in Post.qualified().items():
        info = _parameters(cls)
        info.update(version=cls.version, implementation=f"{cls.__module__}.{cls.__qualname__}")
        if issubclass(cls, ProfilePost):
            info["axis"] = [cls.axis] if isinstance(cls.axis, str) else cls.axis
            if cls.conditional_requires:
                info["conditional_requires"] = {flag: list(names) for flag, names in cls.conditional_requires.items()}
        if hasattr(cls, "requires"):
            info["requires"] = None
            if not info["required_parameters"] and not _factory_fields(cls):
                operation: Any = cls()
                info["requires"] = [query_name(k) for k in operation.requires]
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
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY as registry
    from pynbodyext.calculate.bins.science import query_factories
    from scripts.disclosure_operations import operation_topics

    # The hosts activate their own providers before publishing snapshots.
    columns = _columns(registry)
    factories: dict[str, dict[str, Any]] = {}
    for key, fn in query_factories().items():
        factories[key] = {**_parameters(fn), "module": fn.__module__, "returns": _return_type(fn), "outputs": []}
        # Stacking @query_factory over @derived publishes a shortcut to one
        # column. All derived settings have defaults, so no probing is needed.
        if direct := getattr(fn, "__bin_factory__", None):
            spec = registry.definition(direct)
            if spec is None or spec.func is not inspect.unwrap(fn):
                raise ValueError(f"Invalid shortcut {key!r} to derived column {direct!r}")
            columns[direct].update(factory=key, selector=f"{key}()")
    for name, column in sorted(columns.items()):
        if factory := column.get("factory"):
            if factory not in factories:
                raise ValueError(f"Column {name!r} refers to unregistered query factory {factory!r}")
            factories[factory]["outputs"].append(name)
    pipeline = registry.pipeline
    tables = {
        "derived": columns,
        "statistics": _statistics(registry),
        "transforms": {key: {"version": pipeline.versions.get(key, 0)} for key in pipeline.transform_keys()},
        "posts": _posts(),
        "image_views": _image_views(),
        "query_factories": factories,
    }
    axes = operation_topics("axes", registry)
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
            "Each conditional_requires entry adds columns when the named Boolean setting is enabled.",
            "Implementation names identify source, not necessarily public imports. Version 0 preserves built-in keys.",
        ],
        "syntax": operation_topics("syntax", registry),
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
