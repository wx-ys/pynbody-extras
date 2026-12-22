# FEAT-0059 · Conservative natural-neighbor and DTFE interpolation for visualization

[简体中文](zh-CN.md)

## Goal

Promote the reconstruction experiments from #100 into reusable measured samplers and replayable Cartesian volume recipes. See [ADR-048](../../adr/0048-conservative-mesh-interpolation.md).

## Acceptance criteria

- [x] Support Sibson interpolation by stolen volume and Delaunay linear interpolation in 3D. Check exact sites, constant and affine fields, finite boundaries and periodic translation.
- [x] Derive DTFE vertex densities from masses and incident volumes. Distinguish point samples from conservative Cartesian remapping. Preserve mass for unequal voxels, unresolved generators, seam crossings and zero weights. Reject cropped mass budgets.
- [x] Provide optional C++ implementations for numerical hot paths with reference fallbacks. Validate buffers, missing samples, units and degenerate inputs.
- [x] Use measured scenes, mesh slices, Calculator, VolumePlan, View and existing file and database replay. Keep earlier projections unchanged.

## Verification

Write red tests first, then compare with independent cell volumes, tetrahedral integrals and end-to-end projections. Run the native and reference paths, packaging, static checks, full tests and documentation checks.

## Outcome

Implemented both [interpolators and conservative gridding](../../../pynbodyext/viz/README.md#natural-neighbors-and-dtfe). See the [AGORA comparison](../../../examples/viz_interpolation.py), [periodic mass experiment](../../../benchmarks/compare/viz_reconstruction.py) and [handoff](handoff.md). Merged in [#101](https://github.com/wx-ys/pynbody-extras/pull/101).
