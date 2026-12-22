# FEAT-0055: Compose volume operations, portable Voronoi measurements and multiband images

[简体中文](zh-CN.md)

## Context

After #96 the user requested composable 3D measurements, portable gas geometry and multiband post-processing. Projection already yields physical images, but recipes stop at the volume and RGB display drops scientific units.

## Goal

Connect Bin3D to image plans, persist Voronoi inputs independently of live indexes and process named channels in linear space.

## Non-goals

No new renderer, instrument calibration or dependency. Do not infer periodicity or gas volumes.

## Acceptance criteria

- [x] Eager and bound volume operations support physical smoothing, named gradients, slices and camera projections. Images continue through ImagePost.
- [x] Gas measurements replay from signatures, retain physical sites, fields and explicit periods through storage and build the scene on demand.
- [x] Named channels preserve spatial alignment, allow exposure, PSF, reproducible noise, ratio and colour measurements and produce display RGB.
- [x] C++ accelerates dense grid operations and RGB conversion with tested Python references.

## Design notes

See [ADR 0044](../../adr/0044-volume-posts-and-multiband.md).

## Test plan

Exercise analytical examples, missing data, both computational paths, recipes, storage, imports, project checks, the full test suite and timings.

## Outcome

Implemented the [public workflow](../../volume_rendering.md#chain-physical-measurements-before-display), including ordered multiband storage. All 4,538 Windows tests passed. On the synthetic four-thread workloads the measured speedups ranged from 3.03× to 6.36×. See the [timings, verification and limits](handoff.md). New volume plan keys may require cache refills. Existing keys still replay. Merged in [PR #97](https://github.com/wx-ys/pynbody-extras/pull/97) at `7c174a6`.
