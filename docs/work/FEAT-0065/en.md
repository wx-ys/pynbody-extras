# FEAT-0065 · Align weighted queries across bins, SPH and sightlines

[简体中文](zh-CN.md)

## Goal

Address the review of [FEAT-0064](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0064/en.md) in P6 through P9. See [ADR-054](../../adr/0054-weighted-query-contract.md). The old SPH mean used a different support from dispersion. A literal dotted field could shadow a transformed field after saving.

## Acceptance criteria

- [x] P6. Use the same cell-centred SPH pairs by default. Retain the upstream renderer comparison through explicit `sampling="pynbody"`. Normalize length units, stabilize reductions and check missing values, masks and extreme weights.
- [x] Reject negative input weights on normalized public measurements, including a cancelling pair. Test zero support with zero weights. Keep signed sums, positive support inside a reconstructed segment and the low-level numerical contracts. Fix exact CDF jumps and zero crossings.
- [x] P7. Share query tokens and aliases, preserve distinct literal and transformed results on replay, validate direct projections and support standard moments and extrema.
- [x] P8. Preserve historical interpolation and add explicit inverse CDF percentiles to particle queries with distinct persistent identities.
- [x] P9. Share moment work, neighbor enumeration and percentile ordering within a batch. Measure the native multi-level path and verify against the reference.

## Verification

Run analytic regressions, replay tests, native checks, repository checks and the full suite. Compare the same rays and effective weights on a zoom snapshot outside version control.

## Outcome

[PR #107](https://github.com/wx-ys/pynbody-extras/pull/107) merged on 2026-12-23 (`0177fd8`). [Verification](handoff.md)

See the [particle guide](../../../pynbodyext/calculate/bins/README.md#compare-weighted-distributions) and [camera guide](../../../pynbodyext/viz/README.md#query-distributions-along-a-ray). Regressions cover [query identity](../../../tests/test_weighted_query_resolution.py), [grouped measurements](../../../tests/test_weighted_query_batches.py), [SPH](../../../tests/test_sph_joint_statistics.py) and [sightline thresholds](../../../tests/test_sightline_weight_scales.py).

On 160,801 sightlines, matched inverse CDF P16, P50 and P84 values agreed exactly. The median was unchanged by splitting all chords. The separate spatial SPH control used the original gas coordinates with a specified equivalent-volume smoothing length. The measurements and local scripts remain outside version control.
