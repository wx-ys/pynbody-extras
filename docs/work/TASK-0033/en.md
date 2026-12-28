# TASK-0033: Optimize and parallelize elliptical isophote fitting

## Context

[Issue #159](https://github.com/wx-ys/pynbody-extras/issues/159) follows
[FEAT-0080](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0080/en.md). Iterative fits, pixel-noise projections
and aperture sums share a single thread. Larger images and dense radial
profiles amplify the cost.

## Goal

Reduce single-thread work and run independent measurements concurrently.
Preserve the scientific contract of [ADR-071](../../adr/0071-native-isophotes.md).

## Expected behavior

A measured image, registered operation or image plan can choose automatic
scheduling, serial execution or a positive worker limit. Default version 4
plans keep their existing settings. A serial build accepts the same API.

## Reproduction

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

y, x = np.ogrid[-128:129, -128:129]
image = ImageData(np.exp(-np.hypot(x, y / 0.8) / 40))
serial = image.fit_isophotes(threads=1)
parallel = image.fit_isophotes(threads=4)
```

## Non-goals

Changing scientific defaults, tolerances or noise assumptions. Approximate
parallel initialization of neighbouring radii. Timing assertions in CI.

## Acceptance criteria

- [x] Serial and threaded fits agree on all columns and sample coordinates,
  including failed seeds, fixed geometry, clipped arcs and nearly round sources.
- [x] Aperture membership and finite-pixel sums match a direct calculation.
- [x] All public paths validate thread limits and support recipe replay.
- [x] Demonstrate performance on synthetic images with a reproducible benchmark
  and verify the serial fallback.

## Design notes

Start both directions from the same seed. Retain sequential propagation
inside each direction. Parallelize independent work with local scratch space
and keep the pixel reduction order inside each row.

## Test plan

Check native and public paths, old and new outputs, optional OpenMP builds,
the project checks and the full suite.

## Evidence for review

The first 23 regression cases failed on the missing thread parameter.
With OpenMP enabled, 168 focused tests passed, including the concurrent
calls, package guides and Post boundaries. A separate full extension
build with `PYNBODYEXT_OPENMP=0` passed all 137 isophote tests. The
distribution, lock, Ruff, both mypy, documentation and disclosure checks
passed. The pull request records final suite results.

Run the [scaling benchmark](../../../benchmarks/compare/isophote_scaling.py)
with `--size 1024 --radii 64 --repeats 9`. On Windows with MSVC, CPython
3.11.15 and `OMP_NUM_THREADS=16`, median wall times in milliseconds were

| Geometry | 1 | 2 | 4 | 8 | Auto | Serial / auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Free | 145.64 | 74.16 | 57.46 | 52.12 | 59.10 | 2.46× |
| Fixed | 120.00 | 46.82 | 26.74 | 19.26 | 19.83 | 6.05× |

All columns and sampled coordinates matched the serial run. Each mode
returned 64 usable rings. The free fit took 650 iterations. The fixed
profile measured supplied ellipses with zero iterations. The two rows
represent separate measurements. Timings depend on the runtime and host
load. Extra workers can slow short profiles.

Merged in #160 (`c6c8645`).
