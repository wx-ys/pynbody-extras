## 2026-12-24 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-24 — Codex on Windows

- State: review, local only at the user's request. No issue, remote, push or pull request.
- Done: completed L3 and L4 for the full L1 tool and registration selections, validated owner-aware fallbacks, added docstring declarations and refreshed the packaged catalogue. Installed the local pre-commit hook in this checkout. See the paired specifications for the independent blind trial and fixed replay.
- Red evidence: 3,262 API gaps across the two levels and 434 registration gaps. New scientific member examples initially lacked Notes. An unrecognized API-prefixed alias raised KeyError during Q7. Early full and fast runs also caught a missing zero-baseline example fixture, corrected before the passing partitioned reruns.
- Checks: make check equivalents including metadata, lock, bilingual docs, both audits, catalogue freshness, Ruff and three mypy invocations. The suite in complementary partitions passed 6,883 fast and 71 slow or data cases with 13 warnings. A final 639-test focused rerun includes the three new post-trial cases, the new calculator in a temporary checkout and the affected tests. Four alternative calculations and two generated reductions passed the numerical probes. No numerical code changes in the 46 documented modules by AST comparison.
- Packaging: offline core sdist, core wheel and meta wheel passed artifact checks. Final core wheel SHA-256 69dc99d26836158bb391b75d1641a63dc8117c69d4d9fc194f1545813521604b. Iterated all packaged nodes and sections with isolated standard-library Python. Replayed all 254 recorded calls and independently recounted tokens.
- Commands: uv run --no-sync python scripts/refresh_disclosure.py --check, python -m pytest -m "not data and not slow", python -m pytest -m "data or slow", uv run --no-sync python docs/work/FEAT-0077/probes.py. See replay.py for reader selection.
- Environment: uv-managed CPython 3.11 on Windows with the native extension. No Linux or macOS run. Temporary token meter outside the package dependencies. Scoring covers a single problem set. A bound call does not validate required data or numerical assumptions.
- Next: review scientific conventions when adding estimators. Existing registration-only definitions remain maintained until public owners declare them.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 at [`36f0446`](https://github.com/wx-ys/pynbody-extras/commit/36f0446e555ac1fa7acdba14e773c1b0fcfb3285).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) later replaced the route interface.
