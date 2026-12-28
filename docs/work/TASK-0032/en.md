# TASK-0032: Precompute Fast LIC interpolation and vectorize replay

[简体中文](zh-CN.md) · [FEAT-0079](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0079/en.md)

## Context

Fast LIC reuses streamlines when exploring a fixed detector with new noise or windows.

## Goal

Reduce the cost of replay while preserving the precision and pixel ordering of the original C++ implementation.

## Actual behavior

PR #153 stores double coordinates. Replay repeats cell lookup, bilinear weight construction and accumulation of geometry-dependent hit weights.

## Expected behavior

Reuse interpolation data and process independent values with SIMD where supported. Retain a portable scalar implementation.

## Reproduction

```python
import numpy as np
from pynbodyext.imaging.image import LICCache, line_integral_convolution as lic

u = np.ones((48, 64))
cache = LICCache()
a = lic(u, 0 * u, method="fast", cache=cache, seed=1)
b = lic(u, 0 * u, method="fast", cache=cache, seed=2)
```

## Non-goals

Changes to physical projections, other LIC variants and serialized recipes.

## Acceptance criteria

- [x] Compare scalar and vectorized replay with ordered native batches on masks, edges, tails, changed textures and both kernels.
- [x] Account for owned arrays in the cache budget and check exact limits.
- [x] Report timings, retained storage, process memory and image errors on the same Halo 274 projections as PR #153.
- [x] Compress the SIMD plan without rounding coordinates and reduce the working set of the pixel accumulator.
- [x] Preserve the order of additions for repeated hits across partitions. Compare the new implementation with the SIMD baseline on the same images at one, two and four threads.

## Design notes

Follow ADR-038 for the native array boundary. Keep borrowed textures local to one call and avoid changing compiler flags for unrelated operations.

## Test plan

Rebuild the extension, exercise the scalar and SIMD paths, check documentation and run the full suite.

## Outcome

The [guide](../../line_integral_convolution.md) describes the SSE2 and scalar paths and how to size the cache. In the first experiment on the Halo 274 snapshot 099 gas projection at 640 × 480, median Hann cache-hit time changed from 22.71 ms to 18.36 ms. Cache storage changed from 35.5 MiB to 45.5 MiB. All 1,500 measured arrays matched their baseline on the validation machine.

The follow-up keeps both interpolation fractions and encodes the cell step and flags in one byte. It groups 64 seeds together and replays large batches in up to four disjoint pixel ranges. In a new comparison against the first SIMD build, the same gas map took 18.11 ms versus 15.00 ms on public cache hits. The retained cache decreased from 45.50 MiB to 40.00 MiB. Public results and raw native replay matched the baseline exactly at all tested thread counts. Isolated replay timings varied across processes. See the [handoff](handoff.md) for the protocol.

## Open questions

None. [PR #155](https://github.com/wx-ys/pynbody-extras/pull/155) records the verification results.
