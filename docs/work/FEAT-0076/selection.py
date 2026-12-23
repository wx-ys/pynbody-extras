"""Compare immediate family API listings through two isolated public readers.

Run python -B docs/work/FEAT-0076/selection.py BEFORE_ROOT AFTER_ROOT.
Each root must contain pynbodyext. For token counts, make tiktoken available
to the parent interpreter and set TIKTOKEN_CACHE_DIR to a populated offline
cache. The readers themselves run without site packages.

This controlled, non-blind benchmark measures complete name-to-summary maps,
not scientific reasoning. Setup discovers the families, excluding the separate
stellar bar pilot. Selection starts with those paths. Count each compact JSON
request and response separately, excluding interpreter and chat framing.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def collect(root, compact):
    """Use a fresh interpreter with only the requested installation and the standard library."""
    if not sys.flags.isolated or not sys.flags.no_site:
        raise RuntimeError("Reader workers require -I -S")
    sys.path.insert(0, str(root.resolve(strict=True)))
    from pynbodyext import disclose

    calls = {"setup": [], "selection": []}

    def ask(stage, path, **options):
        request = {"path": path, **options}
        response = disclose(**request)
        calls[stage].append((wire(request), wire(response)))
        return response

    def children(stage, path, **options):
        page = ask(stage, path, **options)
        rows = list(page["children"])
        while "next_offset" in page:
            page = ask(stage, path, **options, offset=page["next_offset"])
            rows.extend(page["children"])
        if len(rows) != page["total"]:
            raise ValueError(f"Incomplete page sequence for {path}")
        return rows

    def previous(path):
        listing = {}
        for child in children("selection", path):
            if child["kind"] != "api":
                continue
            name = child["title"]
            if name in listing:
                raise ValueError(f"Duplicate API name in {path}: {name}")
            summary = child.get("summary")
            if not summary:
                # The public title is a shorter lookup key than the implementation path.
                detail = ask("selection", name)
                if (detail["path"], detail["title"]) != (child["path"], name):
                    raise ValueError(f"Unexpected API resolution for {path}: {name}")
                summary = detail["summary"]
            listing[name] = summary
        return listing

    listings = {}
    for topic in children("setup", "measure"):
        if topic["kind"] != "topic" or topic["path"] == "measure/bars":
            continue
        for family in children("setup", topic["path"], limit=100):
            if family["kind"] != "task":
                continue
            path = family["path"]
            if path in listings:
                raise ValueError(f"Repeated family path: {path}")
            result = ask("selection", path, compact=True, limit=None) if compact else previous(path)
            if not result or not all(
                name.startswith("pynbodyext.") and isinstance(summary, str) and summary.strip()
                for name, summary in result.items()
            ):
                raise ValueError(f"Expected a nonempty qualified name-to-summary map at {path}")
            listings[path] = result
    if {"numpy", "pynbody", "sqlalchemy", "pynbodyext.properties"} & sys.modules.keys():
        raise RuntimeError("A scientific or database dependency was imported")
    return {"calls": calls, "listings": listings}


def run_reader(root, mode):
    command = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        str(root),
    ]
    return json.loads(subprocess.check_output(command, encoding="utf-8"))


def offline_meter():
    """Permit cached encoding data only, even when the token cache is incomplete."""

    def offline(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise RuntimeError("Network access is disabled for this benchmark")

    sys.addaudithook(offline)
    if not os.environ.get("TIKTOKEN_CACHE_DIR"):
        return None
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Token counts unavailable: {error}", file=sys.stderr)
        return None


def report(mode, result, meter):
    rows = result["listings"]
    print(mode, "families", len(rows), "API entries", sum(map(len, rows.values())))
    calls = result["calls"]
    for stage, pairs in (*calls.items(), ("total", calls["setup"] + calls["selection"])):
        if meter is None:
            print(mode, stage, len(pairs), "n/a n/a n/a")
            continue
        sent = sum(len(meter.encode_ordinary(request)) for request, _ in pairs)
        received = sum(len(meter.encode_ordinary(response)) for _, response in pairs)
        print(mode, stage, len(pairs), sent, received, sent + received)


def verify(before, after):
    # The new source summaries move a second sentence into the detailed description.
    revised = {"CataloguePair", "ControlMatch", "TracerParent"}
    differences = set()
    if before.keys() != after.keys() or len(before) != 68:
        raise SystemExit("Expected identical sets of 68 family paths")
    for path in sorted(before):
        old, new = before[path], after[path]
        if old.keys() != new.keys():
            raise SystemExit(f"Different API sets in {path}")
        for name in sorted(old):
            if old[name] != new[name]:
                differences.add(name)
                print("Revised summary", path, name, wire({"before": old[name], "after": new[name]}))
    if differences != {"pynbodyext.properties." + n for n in revised}:
        raise SystemExit("Unexpected differences between the two editions")
    print("Verified identical qualified names in all 68 families and three revised summaries.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    parser.add_argument("--worker", choices=("before", "after"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(wire(collect(args.before, args.worker == "after")))
        return
    if args.after is None:
        parser.error("Supply both reader roots")
    before = run_reader(args.before, "before")
    after = run_reader(args.after, "after")
    meter = offline_meter()
    print("Encoding:", meter.name if meter else "unavailable")
    print("reader stage calls request_tokens response_tokens total_tokens")
    report("before", before, meter)
    report("after", after, meter)
    verify(before["listings"], after["listings"])


if __name__ == "__main__":
    main()
