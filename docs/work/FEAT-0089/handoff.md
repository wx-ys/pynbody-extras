## 2026-12-28 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-28 — Codex / implementation review

- State: review
- Done: implemented P0–P6 and ADR-081. Independent checks found nested coordinate transforms, frame changes on warm grids, raw callbacks, SPH reads, same-unit conversion drift and lossy integer fills. Added regressions for these cases. Confirmed both language examples with portable replay and archive lookup.
- Next: review the changed scientific identities, the new frame lifetime and the calculator column protocol before integration. Keep historical pins separate.
- Commands: managed Python with pytest for the focused, fast and data suites, ruff, both mypy invocations from Makefile, import_graph.py --private-base origin/main, refresh_routes.py --check, refresh_disclosure.py --check, archive_work_item.py --expired and check_docs.py --base origin/main.
- Failing test: new reproductions initially failed. Early broader runs also caught assumptions that restored particles could be read with old labels, a stale catalogue and an import cycle. Updated the contracts and resolved the cycle without extending the allowlist. The local Git shallow-clone test required an unrestricted process on Windows.
- Blockers: no production data migration requested. Human architecture review remains before integration.
- Files: calculate/bins, calculate/nodes, calculate/runtime, extensions/properties, extensions/bin_derived, kernels, util, tests, paired guides and benchmarks/compare/grid_measurements.py.
- Env: Windows, Python 3.11.15, pynbody 2.8.0, NumPy 2.3.5, managed workspace with native extension and local testdata.

## 2026-12-28 — Codex / final verification

- State: review
- Done: verified the two Gadget samples, the benchmark and the complete suite. Detailed measurements and tradeoffs are in both specifications.
- Next: maintainers review ADR-081 and the scientific version changes before integration.
- Commands: pytest -q --tb=short -ra --durations=10, separate data or slow selection, six optional pandas files, both mypy invocations, ruff check, private import diff, docs and discovery checks. Ran the benchmark with 200000 particles per family and 11 repetitions twice per checkout.
- Failing test: none outstanding. Full run had 9343 passes and 11 optional skips, then 101 passes including those skips in the supplementary run. Four full-suite warnings concerned an empty selection, an upstream deprecation and HDF unit inference.
- Blockers: implementation awaits human review before integration.
- Files: see FEAT-0089 and ADR-081.
- Env: same managed environment. Optional pandas loaded only in a separate process from the existing main checkout environment. The final full run was outside the Windows sandbox for the local Git fixture.

## 2026-12-28 — Codex / PR #177

- State: done
- Done: the owner requested integration after reviewing the live stellar queries and the new plan syntax. The feature and base were compared on a mixed-family sample.
- Next: verify the merge and fast-forward local main to the remote commit.
- Commands: checked fixed and equal-count grids, verified the work index and compared the tested tree against the PR.
- Failing test: none outstanding. The optional pandas cases passed in a separate process.
- Blockers: none known. No separate GitHub reviewer approval is claimed.
- Files: FEAT-0089, ADR-081 and the linked guides and benchmark.
- Env: Windows, Python 3.11.15.
