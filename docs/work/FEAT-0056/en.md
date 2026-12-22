# FEAT-0056 · Unify visualization scenes, replayable observations and database field storage

[简体中文](zh-CN.md)

## Context and goal

Following #97, the user requested phases 1–3 of the visualization design. Use one public entry point for measured values, arrays, live simulations, recipes and stored products. Keep the existing physical meanings and cache identities of unrelated operations.

## Acceptance criteria

- [x] Phase 1. Expose pynbodyext.viz, verified array geometry, Bin2D and Bin3D adapters, particle deposition and Voronoi scenes with existing image and volume posts. Accelerate large numerical array preparation in optional C++ with a Python reference.
- [x] Phase 2. Compose named scientific maps and linear bands from fixed cameras and transfer functions. Replay through Calculator, Post, ImagePlan and portable storage. Retain coverage, transmittance and units.
- [x] Phase 3. Browse field metadata without decoding payloads. Support versioned external HDF5 storage and selected reads alongside inline Database values. Verify missing or modified files and stable pinned results.
- [x] Keep SQL optional. Test signatures, imports, native parity, real AREPO data, database reopening, examples and repository checks.

## Non-goals

Shared ray traversal, camera timelines and advanced interpolation are later phases. No implicit particle selection, spatial registration, calibration or file deletion.

## Design and verification

See [ADR-045](../../adr/0045-visualization-and-field-storage.md) and [handoff](handoff.md). Write failing tests before implementation and verify both standalone and composed operations.

## Outcome

Implemented all three phases in [pynbodyext.viz](../../../pynbodyext/viz/README.md). The [AGORA workflow](../../../examples/viz_observation.py) verifies the result after reopening SQLite and HDF5. Four-thread masked array conversion was 2.34× and 2.93× faster on the two synthetic examples. The [handoff](handoff.md) records the test scope and remaining limits. Merged in [PR #98](https://github.com/wx-ys/pynbody-extras/pull/98) at `7ffb1a1`.
