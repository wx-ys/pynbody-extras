"""Replay one recorded round through the public reader in an isolated installation."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def invoke(disclose, request):
    try:
        return disclose(**request)
    except (ValueError, TypeError, KeyError) as exc:
        return {"error": type(exc).__name__, "message": str(exc)}


def replay(disclose, args):
    inputs = "holdout.json" if args.round == "c" else "cases.json"
    cases = json.loads((HERE / inputs).read_text(encoding="utf-8"))
    traces = json.loads((HERE / "calls.json").read_text(encoding="utf-8"))[args.round]
    if list(traces) != [case["id"] for case in cases]:
        raise ValueError("Missing or reordered cases")
    total = [0, 0, 0, 0, 0, 0]
    if not args.payloads:
        print("case calls request response errors first_call through_first tokens")
    for problem in cases:
        case = problem["id"]
        rows = traces[case]
        if not 1 <= len(rows) <= 10 or rows[0][0] not in ({}, {"lang": "zh-CN"}):
            raise ValueError(f"Invalid budget or start in {case}")
        counts = [len(rows), 0, 0, 0, 0, 0]
        for i, (request, sent, received, digest) in enumerate(rows, 1):
            response = invoke(disclose, request)
            raw = wire(response)
            if not args.recheck and hashlib.sha256(raw.encode()).hexdigest() != digest:
                raise ValueError(f"{case} call {i} differs. Check the selected version and catalogue.")
            counts[3] += int("error" in response)
            if args.recheck:
                continue
            counts[1] += sent
            counts[2] += received
            names = (response.get("title", ""), response.get("entry", ""), response.get("details", {}).get("entry", ""))
            if not counts[4] and any(s.rsplit(".", 1)[-1] == problem["operation"] for s in names):
                counts[4] = i
                counts[5] = counts[1] + counts[2]
            if args.payloads:
                print(wire([sent, wire(request), received, raw]))
        if not args.payloads:
            print(case, *counts, sum(counts[1:3]))
        total = [a + b for a, b in zip(total, counts, strict=True)]
    if not args.payloads:
        print("Total", *total, sum(total[1:3]))
    if {"numpy", "pynbody", "pynbodyext.properties", "sqlalchemy"} & sys.modules.keys():
        raise RuntimeError("Discovery loaded a scientific dependency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=["a", "b", "c"])
    parser.add_argument("installation", type=Path, help="Directory containing the installed pynbodyext folder")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--payloads", action="store_true", help="Emit recorded counts and replayed JSON for retokenizing")
    mode.add_argument(
        "--recheck", action="store_true", help="Count API errors on another build, with token columns disabled"
    )
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.flags.no_site:
        parser.error("Use python -I -S to keep the checkout and site packages out of the import path")
    target = args.installation.resolve(strict=True)
    sys.path.insert(0, str(target))
    from pynbodyext import disclose

    replay(disclose, args)


if __name__ == "__main__":
    main()
