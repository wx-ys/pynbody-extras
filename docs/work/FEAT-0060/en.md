# FEAT-0060 · Reduce periodic DTFE memory and accelerate Sibson interpolation

[简体中文](zh-CN.md)

## Goal

Scale [FEAT-0059](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0059/en.md) to larger periodic boxes. Complete the collinear stress test that timed out during #101.

## Acceptance criteria

- [x] Reduce measured peak memory for a large periodic DTFE build. Preserve complete vertex stars, consistent copies at seams, positive basis volumes and the integral over one box.
- [x] Speed up exact Sibson weights for random 3D inputs and for 201 collinear generators. Check finite bounds and anisotropic periods, shifted points, exact sites and independent clipped volumes.
- [x] Keep numerical hot paths in optional C++ and retain reference fallbacks. Do not change public viz, Calculator, Post or storage contracts. Verify per-source conservative resampling.

## Verification

Compare fresh processes on fixed inputs. Check analytic geometry and independent replicas before timing. Run native, fallback, integration, documentation and full regression tests. Record assumptions and hardware limits in the [handoff](handoff.md).

## Outcome

Implemented [block construction and compact periodic lookup](../../adr/0049-periodic-mesh-memory.md), exact slab clipping and two directions of general cell clipping. The [benchmark](../../../benchmarks/compare/viz_mesh_scaling.py) measured a peak of 372 MiB for 300,000 sites, down from 1,209 MiB. This run traded some build and query time for memory. The 108-case stress sweep and a separate 16,385-site line passed. See the [handoff](handoff.md) for timing, error bounds and limits.

Merged in [#102](https://github.com/wx-ys/pynbody-extras/pull/102). Follow-up work on shared geometry and disk grids is tracked in [FEAT-0061](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0061/en.md).
