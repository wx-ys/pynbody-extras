# FEAT-0061 · Reuse interpolation geometry and stream multi-field grids to disk

[简体中文](zh-CN.md)

## Goal

Reuse the spatial work from [FEAT-0060](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0060/en.md) across physical columns and grid blocks. Make very large Cartesian targets usable with the existing visualization and storage interfaces.

## Acceptance criteria

- [x] Reuse one DTFE tessellation and lookup tree across fields, sampling and slices of a measured scene. Keep geometry local to the source, independent of mutable field arrays and outside signatures.
- [x] Evaluate multiple named scalars and mass densities using one set of weights per query batch. Preserve independent units and missing values. Share the optional C++ reductions with the reference path.
- [x] Stream xyz blocks to a complete HDF5 product without allocating the whole target. Preserve the global per-source mass budget for every mass column, including missed supports, finite boundaries, periodic seams and unequal voxel sizes.
- [x] Preserve single-field behavior and support replayable multi-field VolumePlan, ordinary Post operations, HDF5Storage and partial reads. Verify failed writes do not replace existing products.

## Verification

Count geometry and query calls, compare separate and simultaneous fields, and check in-memory, scratch-backed and recomputed grids. Run the full suite, reference paths, native tests and documentation checks.

## Outcome

[PR #103](https://github.com/wx-ys/pynbody-extras/pull/103) merged on 2026-12-23 (`890e34d`). [Verification](handoff.md)

The [visualization guide](../../../pynbodyext/viz/README.md#reuse-a-mesh-and-stream-a-multi-field-grid) shows how to reuse a measured mesh, select several physical fields and read a region from a chunked HDF5 volume. The [snapshot check](../../../benchmarks/compare/viz_snapshot_mesh.py) compares separate and joint samples and verifies both in-memory and disk mass integrals. The source geometry and per-site work arrays still need to fit in memory.

See [ADR-050](../../adr/0050-shared-mesh-grids.md) and the [handoff](handoff.md).
