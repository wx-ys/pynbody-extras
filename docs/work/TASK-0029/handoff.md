## 2026-12-26 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-26 13:03 +08:00 — Codex @ Windows

- State: review
- Done: Classified the full collection and retained the scientific, file recovery, runtime type resolution and import isolation checks. Removed only passing cases. No production package change.
- Failing test: An audit probe on 6f2d783 found the core install on the full job's critical path, four history fixtures opening files and five sampled retired-name tests. The same probe passed after the edits. All 645 focused cases passed with CI metrics and the WAL observer. The independent file-backed database reported WAL/FULL.
- Commands: `uv sync --locked --all-packages --all-extras`, then ten fresh `python -m pytest -rs --durations=60 --junitxml=...` processes with the same working directory, Python 3.11.15, pytest 9.0.2, Agg and two OpenMP threads. Wall time includes startup and exit. No data or slow filters.
- Baseline: b06fdef, seconds 722.818, 538.182, 497.811, 506.769, 495.435, 495.694, 497.853, 501.193, 495.736, 496.259. Median 497.832, total 5,247.750. All ten reported the same 7,511 passes and 11 optional pandas skips. The exact skipped node IDs ran separately ten times under `uv run --no-sync --with pandas==3.1.2`, with 110 passes. Zero observed changes across these runs cannot rule out rare or order-dependent failures.
- Control: #147 merged during measurement. After fast-forwarding to 6f2d783 the unmodified suite took 541.886 s with 7,514 passes and the same 11 skips. The [manual control](https://github.com/wx-ys/pynbody-extras/actions/runs/51891024290) ran for 1,173 s. Windows took 1,168 s including 137 s for isolated core, 118 s for workspace setup, 850 s for pytest and 34 s for the separate SQLite benchmark. Its 6,033 row-changing file commits spent 289.238 s in the commit observer across all active commit attempts.
- Next: Compare local and manual CI outcomes and verify the repository gates.
- Blockers: none.

### Failure evidence from 2026-11-26 03:19:07 to 2026-12-26 03:19:07 UTC

- Reviewed 35 Actions runs including prior attempts, and the check contexts of 253 distinct commits from 91 PRs updated in the window. The 18 automatic PR runs include one cancellation (#74). Of 17 completed runs, one first attempt failed because [Ubuntu timed out downloading certifi](https://github.com/wx-ys/pynbody-extras/actions/runs/49754932736/job/153275278850) on #65. The [same SHA passed](https://github.com/wx-ys/pynbody-extras/actions/runs/49754932736/attempts/2). This gives 1/17 (5.9%) infrastructure failures on first attempts, 0/17 final failures and 0 confirmed flaky pytest failures. Median creation-to-final-update time was 796 s, including the rerun. Three more manual runs matched PR commits (#134, #136, #146) and passed. Including these gives 1/20 (5.0%). Three Sourcery check failures on #70 and #71 were review findings, separate from test runs.
- The remaining 13 pushes passed. The [manual main failure](https://github.com/wx-ys/pynbody-extras/actions/runs/51525766466) included nine Ubuntu Sibson failures and eight gravity comparisons on each of Ubuntu and macOS. [BUG-0024](../BUG-0024/en.md) documents the geometry defect and the overly strict gravity tolerance. Both suites remain in place. They are excluded from the PR failure denominator.
- Local evidence came from retained Codex session and archive tool outputs (37,553 in-window outputs) and 238 pytest result logs after cache exclusions. The scan found 1,509 output observations with failure signals. Counts include repeated results, incomplete snippets and expected development failures. No failure rate is inferred from them. Reviewers used normalized test IDs, fix history and the relevant work records to protect concrete regressions, including BUG-0021–0024, FEAT-0064 and TASK-0021–0022. The ledger dates are UTC observation dates. A short SHA identifies the associated correction. Uncertain cases were kept unless the requirement explicitly retired their only check. Private transcripts and raw logs are excluded.

## 2026-12-26 13:36 +08:00 — Codex @ Windows

- State: review
- Done: The [decision list](changes.csv) covers 27 trims and 24 deletions. All 329 cases of [153 protected functions](good-tests.csv) remain, including four optional pandas cases.
- Full suite: 816d713, wall times 490.828, 513.983 and 509.354 s. Each run passed 7,464 cases with the same 11 optional skips. Three separate pandas rounds passed all 33 checks. The median was 509.354 s, 6.0% below the updated control and 2.3% above the original ten-run median. Timing differences outside the edited modules outweighed their improvement against the earlier median.
- [Hosted candidate](https://github.com/wx-ys/pynbody-extras/actions/runs/51900454170): all seven default jobs passed in 522 s. The optional SQLite comparisons were disabled in both runs. Aggregate job time fell from 2,522 to 2,017 s. Windows finished in 517 s, with a parallel 101 s core job, 80 s workspace setup, 394 s pytest step and 22 s benchmark. The observer recorded 4,707 row-changing file commits and 105.168 s across all active file commits. The previous [PR #146 run](https://github.com/wx-ys/pynbody-extras/actions/runs/51817934573) took 821 s. Host variability limits attribution.
- Checks: Windows equivalents of all make check targets passed. Distribution versions, lockfile, Ruff, both mypy checks, fast suite (7,393 passed, 11 skipped, 71 deselected), work index and disclosure catalogue passed. Run scripts/render_index.py and scripts/check_docs.py after work-item changes.
- Next: Review the PR. Leave the completion and resolution fields for merge.
- Blockers: none.

## 2026-12-26 · Integration in PR #148

- State: done on integration into main
- Done: [PR #148](https://github.com/wx-ys/pynbody-extras/pull/148) records the audit, test changes and parallel core checks. The closing commit changes only TASK-0029 and the generated index.
- Verification: All seven standard jobs passed on [3f723e0](https://github.com/wx-ys/pynbody-extras/actions/runs/51903893360). Windows reported 7,398 passes, 11 optional skips and 66 deselected data cases. The workflow took 851 s, compared with 522 s for the first run and 1,173 s for the control. Windows file-backed commits with row changes stayed at 4,707.
- Commands: `scripts/render_index.py`, `scripts/check_docs.py`, `python -m pytest tests/test_docs_work_items.py tests/test_package_guides.py`, `git diff --check`.
- Next: Retain the completed record for the documented retention period.
- Blockers: none.
