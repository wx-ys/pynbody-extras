# TASK-0029 · Audit regression coverage and reduce test time

[简体中文](zh-CN.md) · [Good tests](good-tests.csv) · [Verification](handoff.md)

## Goal

The maintainer requested an evidence-based purge. Replace the old requirement
to assert the absence of retired names with checks of current behavior.
Keep unsupported-input rejection, scientific comparisons, persistence and import isolation.
A test failure during development is a lead. A failed attempt to use an unfinished feature
alone does not establish a regression. There is no deletion target.

## Acceptance criteria

- [x] Time ten consecutive unfiltered baseline suites, compare node outcomes and exercise optional pandas cases.
- [x] Review 30 days of PR checks, including reruns, manual CI and local agent failures. Identify tests that exposed concrete defects.
- [x] Classify the remaining tests. Remove obsolete or repeated assertions and avoid repeated setup while retaining independent behavioral checks.
- [x] Run the repository checks and compare full local and hosted wall times. Preserve manual dispatch, all platforms, the core-only installation, PostgreSQL and test reports.

## Test plan

Compare whole pytest processes with identical arguments and frozen dependencies.
Compare GitHub Actions creation through completion, including queue time.
Verify fixture changes against the optional journal observer. Record first attempts
separately from retries and cancellations.

## Review decisions

Three reviewers covered test modules A–F, G–R and S–Z. Each decision applies
to a function and all its parameter sets. Of the 3,561 functions on 6f2d783,
153 are [good tests](good-tests.csv), 3,357 are kept, 27 trimmed and 24 deleted.
The ledger records a local failure with a corresponding fix or a specific
observed defect, or links the seven Sibson functions to the failed CI run.
It protects all 329 cases in these families. Individual parameter values
did not necessarily all fail. The handoff explains the evidence limits.

- Delete name-only checks for retired aliases and forwarders, duplicate image and axis checks, assertions about private file placement, class layout and spelling of annotations.
- Trim tests that mix these checks with current behavior. Check the actual data forwarded by the four image views. Block unrelated modules together in one fresh interpreter per public import.
- Keep remaining tests, including evaluations of deferred annotations, malformed store inputs, independent scientific references and real examples. Absence of past failures alone is insufficient grounds for deletion.
- Reuse the source inventory for read-only checks and uv's normal package cache for isolated builds. Use private in-memory SQLite for four history fixtures that return detached values. Keep snapshots, table serialization, reopen, recovery and journal tests.
- Run the isolated core probe in parallel with full workspace tests on every OS. Allow 90 seconds for uv HTTP operations. No test retry or new exclusion is introduced.

## Results

[Changed tests](changes.csv) lists every trim and deletion by baseline name.
All other functions outside the good list are keeps. The 24 deleted functions
account for 46 cases. Combining nine cold imports into five removes four
more cases without dropping any blocked dependency.

| Measure | Before | After |
| --- | ---: | ---: |
| Collected on Windows | 7,525 | 7,475 |
| Local wall time on the PR base and candidate | 541.9 s (1 run) | 509.4 s (median of 3) |
| Time attributed to edited test modules in JUnit XML | 107.1 s | 88.9 s |
| Manual cross-platform workflow | [1,173 s](https://github.com/wx-ys/pynbody-extras/actions/runs/51891024290) | [522 s](https://github.com/wx-ys/pynbody-extras/actions/runs/51900454170) |
| Windows pytest step in CI | 850 s | 394 s |
| File commits with row changes in Windows pytest | 6,033 | 4,707 |

The earlier ten-run median on b06fdef was 497.8 s. The candidate was 2.3% slower
than that median and 6.0% faster than the single updated control. Local timings
do not establish a consistent speedup. Hosted wall time fell by 55.5% in this
pair. Runner speed varies. Ubuntu's pytest step rose from 269 to 331 seconds,
while the full Ubuntu job went from 507 to 505 seconds. The extra core jobs
let each OS start its main suite sooner when runners are available.

For each local run, we summed the JUnit case times of the edited test modules,
including setup and teardown. The median for these modules fell from 97.8 s
in the first ten runs to 88.9 s after the changes. The median for the remaining
modules rose from 386.4 s to 399.7 s. These separate medians exclude process
startup and collection and need not add up to the wall time.

## Outcome

[PR #148](https://github.com/wx-ys/pynbody-extras/pull/148) retains all 329 protected cases
and removes 50 cases overall. The [second workflow run](https://github.com/wx-ys/pynbody-extras/actions/runs/51903893360)
passed all seven standard jobs in 851 s, 27.5% faster than the 1,173 s control.
Both runs recorded 4,707 Windows file-backed commits with row changes. Total job
time on the second run reached 2,551 s, slightly above the control's 2,522 s.
