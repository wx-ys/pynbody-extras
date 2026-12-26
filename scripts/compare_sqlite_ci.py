"""Compare two checked-out revisions serially on one runner with the same SQLite observer."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

# Repeat these workloads in reverse revision order to expose changes in runner speed.
FOCUS = (
    "tests/test_database_catalogues.py",
    "tests/test_database_study.py",
    "tests/test_database_result_queries.py",
    "tests/test_study_preflight_scaling.py",
    "tests/test_study_particle_batches.py",
    "tests/test_orm_catalogues.py",
    "tests/test_orm_selections.py",
    "tests/test_orm_study.py",
)


def paired_totals(before: dict, after: dict) -> tuple[dict, dict]:
    """Compare all baseline cases and fail visibly if any disappeared."""
    missing = before.keys() - after.keys()
    if not before or missing:
        raise ValueError(f"empty or incomplete baseline comparison: {sorted(missing)}")

    changed = [key for key in before if before[key].get("outcomes") != after[key].get("outcomes")]
    if changed:
        raise ValueError(f"baseline outcomes changed: {changed}")

    def totals(tests):
        rows = [tests[key] for key in before]
        driver = [item["file_sqlite"] for item in rows]
        return {
            "tests": len(rows),
            "seconds": sum(sum(item["seconds"].values()) for item in rows),
            "changed_commits": sum(d.get("changed_commits", 0) for d in driver),
            "execute_s": sum(d.get("execute_ns", 0) for d in driver) / 1e9,
            "commit_s": sum(d.get("commit_ns", 0) for d in driver) / 1e9,
        }

    return totals(before), totals(after)


def _measure(root: Path, plugin: str, path: Path, focused: bool) -> dict:
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    args = [str(python), "-m", "pytest", "-q", "-rs", "-m", "not data", "-p", "ab_metrics", f"--ci-metrics={path}"]
    print(f"Measuring {path.stem}", flush=True)
    start = perf_counter()
    subprocess.run(
        args + (list(FOCUS) if focused else []), cwd=root, env={**os.environ, "PYTHONPATH": plugin}, check=True
    )
    elapsed = perf_counter() - start
    print(f"sqlite-compare {path.stem} process_s={elapsed:.3f}", flush=True)
    return {"process_s": elapsed, "tests": json.loads(path.read_text(encoding="utf-8"))["tests"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    roots = {"before": args.before.resolve(), "after": args.after.resolve()}
    for name in (".python-version", "uv.lock"):
        if (roots["before"] / name).read_bytes() != (roots["after"] / name).read_bytes():
            raise ValueError(f"comparison requires matching {name}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    with TemporaryDirectory() as plugin:
        # Load only the observer from the candidate, keeping source, tests and environments separate.
        shutil.copyfile(Path(__file__).with_name("ci_metrics.py"), Path(plugin) / "ab_metrics.py")
        for scope, order in (("full", ("before", "after")), ("focus", ("after", "before"))):
            runs = {
                key: _measure(roots[key], plugin, output / f"{scope}-{key}.json", scope == "focus") for key in order
            }
            old, new = paired_totals(runs["before"]["tests"], runs["after"]["tests"])
            report[scope] = {"before": old, "after": new}
            for key, row in report[scope].items():
                row["process_s"] = runs[key]["process_s"]
                print(f"sqlite-compare {scope}-{key} {json.dumps(row)}", flush=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
