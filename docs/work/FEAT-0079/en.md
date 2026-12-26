# FEAT-0079: Line integral convolution on measured vector maps

[简体中文](zh-CN.md) · [Imaging boundary](../../adr/0056-simulation-imaging-and-figures.md)

## Context

A galaxy seen edge-on needs separate encodings for the orientation of gas or magnetic fields and the sign of radial gas motion.

## Goal

Compute a reproducible line integral convolution (LIC) texture from two registered screen components. Support bin fields, camera maps and detached images.

## Actual behavior

Panels draw arrows and streamlines. There is no shared LIC operation.

## Expected behavior

Return a dimensionless ImageData, keep the reference geometry, and allow a separate overlay on a measured panel.

## Reproduction

```python
import numpy as np
from pynbodyext.imaging.image import line_integral_convolution
u = np.ones((6, 8))
assert line_integral_convolution(u, 0 * u).shape == u.shape
```

## Non-goals

Three-dimensional field line tracing, mass flux measurements and new calculator hosts are outside scope.

## Acceptance criteria

- [x] Test a known convolution, reversal symmetry, unit and spacing conversion, reproducibility, masks and boundaries.
- [x] Reject misaligned or nonuniform grids. Preserve bin orientation and avoid drawing imports during numerical work.
- [x] Overlay measured fields through Panel.lic without changing the scalar layer. Bind two names on one observation or saved grid for replay.
- [x] Inspect edge-on gas and magnetic maps on a real simulation and document physical interpretation.
- [x] Support Fast LIC with streamline reuse, two-pass Enhanced LIC, OLIC and FROLIC on the numerical, panel and Post paths. Preserve direct LIC defaults.
- [x] Add UFLIC for a registered velocity sequence with explicit times, forward pathline scattering and texture feedback. Test changing fields and missing support.
- [x] Compare images and wall time on the same detector. Use snapshots 098 and 099 as measured endpoints and identify interpolation, setup and per-frame costs.
- [x] Accelerate all six methods through the optional native extension. Check masks, seeded textures, repeatability, fallback and performance against the NumPy reference on the same projections.
- [x] Move Fast LIC seed selection, scheduling, ordered accumulation and normalization into a single native image call. Keep NumPy random inputs and the older fallback.
- [x] Allow explicit, memory-bounded reuse of steady paths through the numerical and panel APIs. Verify invalidation, noise and kernel changes, and compare against the previous native build on identical detector inputs.

## Design notes

Use a caller-owned single-entry cache for fixed steady geometries. Store a snapshot of the prepared pixel field and native path data, with separate treatment for sparse droplet sites. Retain neither user-owned arrays nor rendered values. Keep time-varying pathlines and cache state out of static recipes.

Reuse the existing C++17 image boundary under ADR-038. Python owns the detector, units, sampling settings and random draws. The optional synchronous kernels borrow the prepared arrays. Keep the Python reference when a symbol is missing. Backend availability must not change recipe identity. Review native code before merging.

Follow ADR-056. Put the two-image operation in imaging.image, expose it through both image namespaces and add the public export to the contract. Keep scalar ImagePost single-source. A value Post selects both components on a common source. Keep display settings on the panel. Route steady variants through method selection. UFLIC takes a sequence of registered velocity maps and times in a separate numerical call.

## Test plan

Run focused tests, documentation and disclosure checks, static checks and the full suite.

## Outcome

[PR #153](https://github.com/wx-ys/pynbody-extras/pull/153) adds the five steady methods, UFLIC and optional C++ kernels. Steady image and panel calls accept a bounded `LICCache`. On the 640 × 480 snapshot 099 gas projection, the earlier batch implementation took 129.9 ms, the whole-image Fast LIC kernel took 82.2 ms and a cache hit took 22.9 ms. These four-thread medians exclude projection and plotting.

[The guide](../../line_integral_convolution.md) covers all six methods, replay, side-on camera projections and interpolation between two epochs. See [the handoff](handoff.md) for the real snapshot and test evidence.

## Open questions

None for the initial planar operation.
