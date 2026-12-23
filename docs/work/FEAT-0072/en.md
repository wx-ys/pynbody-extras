# FEAT-0072 · Accelerate compatible SPH batches, reuse smoothing lengths and verify full-resolution zooms

[简体中文](zh-CN.md) · [Issue #126](https://github.com/wx-ys/pynbody-extras/issues/126) · [ADR-057](../../adr/0057-compatible-sph-execution.md)

## Scope

Preserve the numerical contract of explicit upstream sampling and default centre sampling. Reuse smoothing lengths and independent work across maps. Keep native indexing and reductions in a separate proposal.

## Acceptance criteria

- [x] P0. Add a reproducible benchmark with fresh measurements, resident fields and strict pixel, unit and mask checks. Report approximate zoom error separately.
- [x] P1. Plan independent upstream sums, means and RMS projections. Share identical effective denominators. Bound parallel work, preserve per-image arithmetic and leave the default centre sampler intact.
- [x] P2. Reuse verified smoothing lengths in memory or an optional local cache. Preserve source, units, context and particle identity. Reject stale prepared inputs and handle damaged files.
- [x] P3. Make full-resolution the zoom example default. Keep the prior approximate mode explicit, preserve selection and depth, scope subset reuse and replay existing maps.

## Verification

Use synthetic regressions and a local TNG-style snapshot. Run repository checks and the full suite. See [handoff](handoff.md).

## Outcome

[PR #129](https://github.com/wx-ys/pynbody-extras/pull/129) implements [ADR-057](../../adr/0057-compatible-sph-execution.md). See the [benchmark](../../../benchmarks/README.md) and [examples](../../../examples/README.md).
