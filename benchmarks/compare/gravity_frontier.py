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


def _axes(ax, points, best, budget):
    """Choose readable ticks for short sweeps and preserve zero-error oracles."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

    slowest = max(p["seconds"] for p in points)
    if slowest / best[0]["seconds"] >= 10:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    levels = [p["error"] for p in points]
    if budget is not None:
        levels.append(budget)
    positive = [e for e in levels if e > 0]
    if positive and max(positive) / min(positive) >= 10:
        if min(levels) == 0:
            # A reference can reproduce itself exactly. Keep zero
            # visible without showing an unphysical negative domain.
            ax.set_yscale("symlog", linthresh=min(positive) / 2)
            ax.set_ylim(bottom=0)
        else:
            ax.set_yscale("log")
    else:
        if positive:
            # Label the data range on a linear axis without squeezing
            # close measurements into a narrow band at the top.
            span = max(max(levels) - min(levels), 0.04 * max(levels))
            ax.set_ylim(max(0, min(levels) - 0.12 * span), max(levels) + 0.12 * span)
        else:
            ax.set_ylim(0, 1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6) if positive else FixedLocator([0]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))


def _budget_note(fig, ax, best, budget, factor, unit):
    """Highlight the fastest eligible point and identify the measured choice."""
    if budget is not None:
        within = next((p for p in best if p["error"] <= budget), None)
        fig.text(0.78, 0.355, "Fastest within ceiling", fontsize=10, weight="bold", color="#173451")
        if within is None:
            note = "No measured option"
        else:
            x = within["seconds"] * factor
            err = within["error"]
            ax.scatter(
                [x], [err], marker="o", s=170, facecolor="none", edgecolor="#263a55", lw=1.3, zorder=4, clip_on=False
            )
            options = json.loads(within["options"])
            parts = []
            if "mesh" in options:
                parts.append(f"{options['mesh']}³ {options['assignment'].upper()}")
                if options.get("interlace"):
                    parts.append("interlaced")
            if "theta" in options:
                parts.append(f"p = {options['multipole_order']}, θ = {options['theta']:g}")
            note = "\n".join([within["method"], *parts, f"{x:.3g} {unit}", f"Error {err:.3g}"])
        fig.text(0.78, 0.325, note, fontsize=10, va="top", color="#314862", linespacing=1.45)


def draw(groups, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    # One page per problem avoids rescaling or silently mixing samples.
    with PdfPages(args.plot) as pdf:
        for i, (key, points) in enumerate(groups.items(), 1):
            case = dict(zip((*_MATCH, "threads", "reference"), key, strict=True))
            fig, ax = plt.subplots(figsize=(10, 5.8))
            fig.subplots_adjust(left=0.13, right=0.74, top=0.80, bottom=0.16)
            best = list(frontier(points))
            slowest = max(p["seconds"] for p in points)
            factor, unit = (1000, "ms") if slowest < 5.0 else (1, "s")
            ax.plot(
                [p["seconds"] * factor for p in best], [p["error"] for p in best], lw=1.5, color="#66798a", zorder=1
            )
            for name, (color, marker) in _STYLES.items():
                pset = [p for p in points if p["method"] == name]
                if pset:
                    ax.scatter(
                        [p["seconds"] * factor for p in pset],
                        [p["error"] for p in pset],
                        color=color,
                        marker=marker,
                        label=name,
                        s=57,
                        clip_on=False,
                        edgecolor="white",
                        linewidth=0.8,
                        zorder=2,
                    )
            if args.budget is not None:
                ax.axhline(args.budget, linestyle="--", color="#787b83", label="error ceiling", lw=1)
            _axes(ax, points, best, args.budget)
            ax.set_xlabel(
                {"cold": "Layout + copy + prepare + first query", "self": "All sources", "warm": "Warm query"}[
                    args.phase
                ]
                + f" ({unit})"
            )
            ax.set_ylabel(f"{args.quantity.capitalize()} {args.scale.replace('_', ' ')} error ({args.statistic})")
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(alpha=0.2)
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
            _budget_note(fig, ax, best, args.budget, factor, unit)
            kernel = case["kernel"] if case["kernel"] != "No" else "Newtonian"
            if case["mixed"]:
                kernel += " (mixed)"
            title = f"{i:02d}    {case['boundary'].capitalize()} {case['force_model']} field   /   {case['distribution']}   /   N = {case['n']:,}"
            targets = "reference rows" if args.phase == "self" else "probes"
            count = min(case["n"], case["queries"]) if args.phase == "self" else case["queries"]
            sub = (
                f"{kernel}   •   h = {case['softening']:g}   •   {count} {targets}   •   {case['threads']} threads   •   seed {case['seed']}"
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
