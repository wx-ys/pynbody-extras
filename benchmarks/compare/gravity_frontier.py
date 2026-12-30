"""Find accuracy/time Pareto fronts in gravity_solvers.py JSON Lines.

Keep physical samples, observables and thread counts separate. A time
budget or error ceiling is meaningful only within one such group.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

_MATCH = (
    "n",
    "distribution",
    "seed",
    "queries",
    "tidal",
    "kernel",
    "softening",
    "mixed",
    "boundary",
    "force_model",
    "platform",
    "python",
    "numpy",
    "scipy",
)
_STYLES = {
    "direct": ("#263a55", "s"),
    "tree": ("#d56824", "o"),
    "fmm": ("#007d80", "^"),
    "ewald": ("#263a55", "s"),
    "tree_ewald": ("#a4425a", "o"),
    "fmm_ewald": ("#7a3ba6", "^"),
    "pm": ("#007d80", "o"),
    "p3m": ("#345bae", "D"),
    "treepm": ("#d56824", "o"),
    "fmmpm": ("#007d80", "^"),
}


def observations(records, phase, quantity, scale, statistic):
    """The reference, error metric and workload must agree for each front."""
    groups = defaultdict(list)
    for row in records:
        is_self = phase == "self"
        field = "self_error" if is_self else "query_error"
        errors = row.get(field, {}).get(quantity, {}).get(scale)
        if errors is None:
            continue
        error = errors[statistic]
        seconds = (
            (row.get("layout_s", 0) + row["copy_s"] + row["build_s"] + row["first_s"])
            if phase == "cold"
            else row[phase + "_s"]
        )
        if not (math.isfinite(error) and error >= 0 and math.isfinite(seconds) and seconds > 0):
            raise ValueError("Expected finite, nonnegative errors and positive times.")
        options = row["options"]
        reference = json.dumps(row["reference"], sort_keys=True)
        key = (*[row[name] for name in _MATCH], options["threads"], reference)
        groups[key].append(
            {
                "seconds": seconds,
                "error": error,
                "layout": row.get("layout", "input"),
                "method": options["method"],
                "peak_mib": row["self_peak_mib" if is_self else "query_peak_mib"],
                "options": json.dumps(options, sort_keys=True),
            }
        )
    return groups


def frontier(points):
    """Select non-dominated measurements, keeping one representative of an exact tie."""
    limit = math.inf
    for point in sorted(points, key=lambda q: (q["seconds"], q["error"], q["options"])):
        if point["error"] < limit:
            yield point
            limit = point["error"]


def write(groups, stream, args):
    keys = (*_MATCH, "threads", "reference")
    columns = (
        "group",
        "phase",
        "quantity",
        "scale",
        "statistic",
        "front",
        "within_budget",
        "method",
        "layout",
        "seconds",
        "error",
        "peak_mib",
        "options",
        *keys,
    )
    output = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    output.writeheader()
    for i, (key, points) in enumerate(groups.items(), 1):
        chosen = {id(p) for p in frontier(points)}
        for p in sorted(points, key=lambda q: q["seconds"]):
            output.writerow(
                {
                    **dict(zip(keys, key, strict=True)),
                    **p,
                    "group": i,
                    "phase": args.phase,
                    "quantity": args.quantity,
                    "scale": args.scale,
                    "statistic": args.statistic,
                    "front": id(p) in chosen,
                    "within_budget": "" if args.budget is None else p["error"] <= args.budget,
                }
            )


def draw(groups, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    # One page per problem avoids rescaling or silently mixing samples.
    with PdfPages(args.plot) as pdf:
        for i, (key, points) in enumerate(groups.items(), 1):
            case = dict(zip((*_MATCH, "threads", "reference"), key, strict=True))
            fig, ax = plt.subplots(figsize=(9.4, 5.4))
            fig.subplots_adjust(left=0.13, right=0.78, top=0.80, bottom=0.16)
            best = list(frontier(points))
            ax.plot([p["seconds"] for p in best], [p["error"] for p in best], lw=1.5, color="#66798a", zorder=1)
            for name, (color, marker) in _STYLES.items():
                pset = [p for p in points if p["method"] == name]
                if pset:
                    ax.scatter(
                        [p["seconds"] for p in pset],
                        [p["error"] for p in pset],
                        color=color,
                        marker=marker,
                        label=name,
                        s=57,
                        edgecolor="white",
                        linewidth=0.8,
                        zorder=2,
                    )
            if args.budget is not None:
                ax.axhline(args.budget, linestyle="--", color="#787b83", label="error ceiling", lw=1)
            ax.set_xscale("log")
            positive = [p["error"] for p in points if p["error"] > 0]
            if positive:
                if len(positive) < len(points) or args.budget == 0.0:
                    ax.set_yscale("symlog", linthresh=min(positive) / 2)
                else:
                    ax.set_yscale("log")
            ax.set_xlabel(
                {"cold": "Layout + copy + prepare + first query", "self": "All sources", "warm": "Warm query"}[
                    args.phase
                ]
                + " (s)"
            )
            ax.set_ylabel(f"{args.quantity.capitalize()} {args.scale.replace('_', ' ')} error ({args.statistic})")
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(alpha=0.2)
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
            kernel = case["kernel"] if case["kernel"] != "No" else "Newtonian"
            if case["mixed"]:
                kernel += " (mixed)"
            title = f"{i:02d}    {case['boundary'].capitalize()} {case['force_model']} field   /   {case['distribution']}   /   N = {case['n']:,}"
            sub = (
                f"{kernel}   •   h = {case['softening']:g}   •   {case['queries']} probes   •   {case['threads']} threads   •   seed {case['seed']}"
                + ("   •   tides" if case["tidal"] else "")
            )
            fig.text(0.13, 0.918, title, color="#173451", fontsize=15, fontweight="bold")
            fig.text(0.13, 0.86, sub, color="#516373", fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)


def read(files):
    for path in files:
        with path.open(encoding="utf-8") as rows:
            for line in rows:
                if line.strip():
                    yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--phase", choices=["warm", "cold", "self"], default="warm")
    parser.add_argument("--quantity", choices=["potential", "acceleration", "tidal"], default="acceleration")
    parser.add_argument("--scale", choices=["absolute", "relative", "near_zero_absolute"], default="relative")
    parser.add_argument("--statistic", choices=["median", "p95", "p99", "max"], default="p99")
    parser.add_argument("--budget", type=float, help="Mark all measurements under this error ceiling.")
    parser.add_argument("--output", type=Path, help="Write CSV to a new file instead of stdout.")
    parser.add_argument("--plot", type=Path, help="Create one PDF page per matched problem.")
    args = parser.parse_args()
    if args.budget is not None and not (math.isfinite(args.budget) and args.budget >= 0):
        parser.error("Choose a finite nonnegative error ceiling.")
    if args.plot and (args.plot.exists() or args.plot == args.output or args.plot.suffix.lower() != ".pdf"):
        parser.error("Choose a new, separate .pdf path.")
    groups = observations(read(args.files), args.phase, args.quantity, args.scale, args.statistic)
    if not groups:
        parser.error("No measurements of this quantity, phase and error scale. Try absolute errors for a lattice.")
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            write(groups, stream, args)
    else:
        write(groups, sys.stdout, args)
    if args.plot:
        draw(groups, args)


if __name__ == "__main__":
    main()
