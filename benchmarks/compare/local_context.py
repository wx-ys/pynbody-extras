"""Measure reading and dependency scope on a checkout without executing its providers."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.locate import locate
from tests.import_graph import PACKAGE, cyclic_components, package_name, private_edges, runtime_importers


def structure(root: Path) -> dict[str, object]:
    """Apply the same import rules to the baseline and candidate checkouts."""
    sources = root / PACKAGE
    graph = runtime_importers(sources, package_root=root)
    internal = Counter(target for edges in graph.values() for target in set(edges) & graph.keys())
    cycles = cyclic_components(graph)
    return {
        "files": len(graph),
        "internal_edges": sum(internal.values()),
        "private_edges": sum(
            len(private_edges(package_name(path, root), path.read_bytes())) for path in sources.rglob("*.py")
        ),
        "cycles": len(cycles),
        "cycle_edges": sum(len(set(graph[node]) & set(group)) for group in cycles for node in group),
        "import_hotspots": internal.most_common(5),
        "guide_lines": {
            path: len((root / path).read_text(encoding="utf-8").splitlines())
            for path in ("README.md", "AGENTS.md", "CONTEXT.md", "pynbodyext/AGENTS.md")
        },
    }


def query_scope(symbol: str) -> dict[str, object]:
    """Measure the first reading path and expose follow-ups, including indirect consumers."""
    item = locate(symbol)
    files = {item["definition"].split(":")[0], item["guides"][0]}
    checks = list(dict.fromkeys(item["tests"][:1] + item["integration"][:2]))
    return {
        "definition": item["definition"],
        "role": item["role"],
        "first_files": sorted(files.union(checks)),
        "dependencies": len(item["dependencies"]),
        "call_sites": len(item["callers"]),
        "indirect": item["consumers"],
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="a separate clean source checkout")
    args = parser.parse_args()
    result = {}
    if args.baseline:
        result["baseline"] = structure(args.baseline.resolve())
    result["candidate"] = structure(ROOT)
    tasks = ("calculator/AbundanceProfile", "calculator/SurfaceMassFlux", "surface_mass_flux", "SavedResultRef")
    result["tasks"] = {symbol: query_scope(symbol) for symbol in tasks}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
