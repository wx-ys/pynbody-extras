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
- [ ] Run the repository checks and compare full local and hosted wall times. Preserve manual dispatch, all platforms, the core-only installation, PostgreSQL and test reports.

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
