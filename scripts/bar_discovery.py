"""Select a stellar-bar analysis from declared inputs without importing pynbodyext or reading particles."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "docs/agent"
CATALOG = json.loads((GUIDES / "bars.json").read_text(encoding="utf-8"))
ENTRIES = {route["entry"] for route in CATALOG["routes"].values()}
for relation in ("composition", "products"):
    ENTRIES.update(CATALOG[relation])
    ENTRIES.update(CATALOG[relation].values())
SECTIONS = {
    "call": ("Parameters", "Returns", "Attributes", "Raises", "Warnings"),
    "science": ("Notes", "References"),
    "example": ("Examples",),
}


def required_fields(goal, source):
    """Reuse the registered column dependencies for the default and speed options."""
    velocity = goal != "shape"
    if source == "modes":
        return ["modes", "r_min", "r_max", "amplitude", "angle"] + (["pattern_speed"] if velocity else [])
    if source in {"grid", "profile"}:
        registry = json.loads((GUIDES / "registries.json").read_text(encoding="utf-8"))
        return registry["posts"]["profile.bar"]["pattern_speed_requires" if velocity else "requires"]
    return ["pos", "mass"] + (["vel"] if velocity else [])


def select(goal, source, fields=None, *, frame="unknown", geometry="unknown", mode2="unknown"):
    """Return a decision about declarations. A ready result still needs numerical validation."""
    if goal == "speed":
        return {
            "status": "choose",
            "alternatives": {
                k: {"definition": v, "sources": [s for s, goals in CATALOG["sources"].items() if k in goals]}
                for k, v in CATALOG["goals"].items()
                if k != "shape"
            },
        }
    base = {"goal": goal, "definition": CATALOG["goals"][goal], "source": source}
    route_id = CATALOG["sources"][source].get(goal)
    if route_id is None:
        return {**base, "status": "blocked", "missing": ["stars"], "requires": required_fields(goal, "stars")}
    route = CATALOG["routes"][route_id]
    required = required_fields(goal, source)
    missing = [] if fields is None else sorted(set(required) - set(fields))
    unknown = ["fields"] if fields is None else []
    evidence = {"frame": (frame, "confirmed")}
    if goal in {"shape", "peak"}:
        evidence["geometry"] = (geometry, "rxy")
    if source == "modes":
        evidence["mode2"] = (mode2, "confirmed")
    for key, (actual, expected) in evidence.items():
        if actual == "unknown":
            # New plans declare rxy. Genuine FourierModes values already require it.
            if key != "geometry" or source in {"profile", "grid"}:
                unknown.append(key)
        elif actual != expected:
            missing.append(key)
    result = {
        **base,
        "entry": route["entry"],
        "requires": required,
        "missing": missing,
        "unknown": unknown,
        "status": "blocked" if missing else "verify" if unknown else "ready",
        "guide": "bars.md#" + route["anchor"],
        "check": route["check"],
    }
    if goal == "shape":
        result["check"] += " Require detected before reading length (kpc) or angle (rad)."
    elif goal == "peak":
        rate = "pattern_speed" if source == "modes" else "peak_pattern_speed"
        result["check"] += f" Require detected and finite {rate} (km/s/kpc)."
    if result["status"] == "ready":
        result["call"] = route["calls"][goal]
    return result


def extract(entry, section):
    """Follow an export to its actual source and read only the requested NumPy sections."""
    with (GUIDES / "inventory.csv").open(encoding="utf-8", newline="") as stream:
        row = next(
            r
            for r in csv.DictReader(stream)
            if r["role"] != "module" and (entry == r["definition"] or entry in r["exports"].split())
        )
    path = Path(row["source"])
    module = ".".join(path.with_suffix("").parts).removesuffix(".__init__")
    node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef = ast.parse((ROOT / path).read_bytes())
    for name in row["definition"].removeprefix(module + ".").split("."):
        node = next(
            item
            for item in node.body
            if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name
        )
    parts = re.split(r"^([A-Za-z ]+)\n-+\n", ast.get_docstring(node) or "", flags=re.MULTILINE)
    if section == "decision":
        return {"summary": row["summary"], "role": row["role"]}
    blocks = dict(zip(parts[1::2], parts[2::2], strict=True))
    return {k: blocks[k].strip() for k in SECTIONS[section] if k in blocks}


def describe(result, section):
    """Expand only a supported route. Keep blocked requests free of executable snippets."""
    if section == "decision" or result["status"] != "ready":
        return result
    goal = result["goal"]
    route = CATALOG["routes"][CATALOG["sources"][result["source"]][goal]]
    if section == "example":
        entry = route["entry"]
        prefix = ""
        if goal in {"shape", "peak"} and result["source"] == "stars":
            prefix = (
                "from pynbodyext.calculate import Bin1D\n"
                "# Example radii only. Choose the radial range and resolution for your galaxy.\n"
                'rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)\n'
            )
        elif not entry.endswith(".bar"):
            module, _, name = entry.rpartition(".")
            prefix = f"from {module} import {name}\n"
        return {**result, "doc": prefix + "result = " + result["call"]}
    entry = route.get("science", route["entry"]) if section == "science" else route["entry"]
    return {**result, "doc_entry": entry, "doc": extract(entry, section)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--goal", choices=["speed", *CATALOG["goals"]])
    target.add_argument(
        "--entry", choices=sorted(ENTRIES), metavar="PATH", help="Read one pilot docstring by qualified name"
    )
    parser.add_argument("--source", choices=CATALOG["sources"])
    parser.add_argument("--fields", help="Comma-separated available names. Omit for unknown.")
    parser.add_argument("--geometry", default="unknown", help="Actual annular axis, independent of display alias")
    parser.add_argument(
        "--frame",
        choices=["confirmed", "unknown", "invalid"],
        default="unknown",
        help="Confirm selection, units, centring, xy alignment, and rest velocity for rates",
    )
    parser.add_argument(
        "--mode2",
        choices=["confirmed", "unknown", "invalid"],
        default="unknown",
        help="Confirm that the Fourier dictionary has exactly one m=2 column",
    )
    parser.add_argument("--section", choices=["decision", *SECTIONS], default="decision")
    args = parser.parse_args()
    if not args.goal and (
        args.source or args.fields is not None or any(x != "unknown" for x in (args.geometry, args.frame, args.mode2))
    ):
        parser.error("Supply --goal to check input declarations")
    if args.entry:
        result = {"entry": args.entry, "doc": extract(args.entry, args.section)}
    elif not args.goal:
        result = {key: CATALOG[key] for key in ("topic", "goals", "sources")}
        result["entries"] = sorted(ENTRIES)
    else:
        if not args.source and args.goal != "speed":
            parser.error("--source is required for a specific measurement")
        fields = None if args.fields is None else [s.strip() for s in args.fields.split(",")]
        decision = select(args.goal, args.source, fields, frame=args.frame, geometry=args.geometry, mode2=args.mode2)
        result = describe(decision, args.section)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
