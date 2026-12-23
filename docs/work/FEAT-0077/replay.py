"""Check recorded public requests against a chosen isolated installation.

Run python -I -S -X utf8 replay.py ROUND ROOT. Pass --payloads to independently
tokenize the JSON strings. The installed reader and this script need no extras.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=("before", "after", "final"))
    parser.add_argument("installation", type=Path)
    parser.add_argument("--payloads", action="store_true")
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.flags.no_site:
        parser.error("Use python -I -S")
    root = args.installation.resolve(strict=True)
    sys.path.insert(0, str(root))
    from pynbodyext import disclose

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    traces = json.loads((HERE / "calls.json").read_text(encoding="utf-8"))[args.round]
    if list(traces) != [case["id"] for case in cases]:
        raise ValueError("Missing or reordered tasks")
    if not args.payloads:
        print("case calls request response errors total")
    totals = [0] * 5
    for case, rows in traces.items():
        if not 1 <= len(rows) <= 10 or rows[0][0] != {}:
            raise ValueError(f"Invalid initial query or budget for {case}")
        sent = received = errors = 0
        for index, (request, a, b, digest) in enumerate(rows, 1):
            try:
                result = disclose(**request)
            except (ValueError, TypeError, KeyError) as exc:
                result = {"error": type(exc).__name__, "message": str(exc)}
            raw = wire(result)
            if hashlib.sha256(raw.encode()).hexdigest() != digest:
                raise ValueError(f"{case} call {index} changed. Check the selected reader and catalogue.")
            if args.payloads:
                print(wire([a, wire(request), b, raw]))
            sent += a
            received += b
            errors += int("error" in result)
        counts = [len(rows), sent, received, errors, sent + received]
        totals = [x + y for x, y in zip(totals, counts, strict=True)]
        if not args.payloads:
            print(case, *counts)
    if not args.payloads:
        print("Total", *totals)
    if {"pynbody", "numpy", "sqlalchemy", "pynbodyext.properties"} & sys.modules.keys():
        raise RuntimeError("Reader imported a scientific dependency")


if __name__ == "__main__":
    main()
