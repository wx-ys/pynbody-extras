# FEAT-0048 · Reduce bin assignment copies and parallelize heavy direct gravity queries

[中文](zh-CN.md) · [ADR-037](../../adr/0037-bin-assignment-and-direct-gravity.md) · [Verification](handoff.md)

## Goal

Reduce temporary allocations when constructing ordinary bins and use existing
OpenMP support for direct gravity queries with many sources and a few dozen
to a few hundred targets. Preserve public calls, units and physical estimators.

## Acceptance criteria

- [x] Check exact and adjacent floating edges, rightmost inclusion, gaps,
  large integers, non-finite values, read-only views and empty selections.
- [x] Flatten the original axis index arrays without gathering copies of each
  axis. Preserve the rejection sentinel, stable particle order and CSR offsets.
- [x] Keep source summation order fixed. Check thread limits, workload
  thresholds, Newtonian acceleration and softened potential in C++.
- [x] Compare full calls on the same Gadget particles with one, four and
  default OpenMP threads. Check output bytes, shapes, types and units and
  record both improvements and control timings.

## Scope

No new binding, dependency, option, tree cache or SPH percentile algorithm.
The [handoff](handoff.md) records the baseline, workload and reproduction steps.

## Outcome

Bin assignment avoids intermediate copies. Direct gravity work is split for large source samples. Timings depend on the batch size.

[PR #88](https://github.com/wx-ys/pynbody-extras/pull/88) merged on 2026-12-21 (`c67556f`). [Verification](handoff.md)
