# FEAT-0050 · Project and render Cartesian volume fields with a shared camera

[中文](zh-CN.md) · [Decision](../../adr/0039-cartesian-volume-rendering.md) · [Verification](handoff.md)

## Goal

Use one camera for a scientific projection and an ordered multi-field rendering
of an existing Cartesian measurement. Preserve the typed bin API and layering.
The old ProjectionImage rejects live off-axis maps with axes and edges.

## Acceptance criteria

- [x] Expose a detached volume from Field3D and its recipe. Preserve axis order,
  physical units and geometry after replay. Reject incompatible companion fields.
- [x] Share orthographic and perspective geometry with finite projections and
  light cones. Connect projected scalars to ImageData without user transposes.
- [x] Compose unit-aware field windows and opacity along ordered chords. Verify
  uniform slabs, opposite views, gaps, nonuniform grids and batch invariance.
- [x] Check a real AREPO snapshot, provide a runnable visualization and record
  the numerical limits of the chosen deposition and transfer model.
- [x] Run focused tests, the repository checks and the full suite.

## Scope

Use existing Cartesian fields. Original Voronoi traversal, animation, GPU
rendering and calibrated emission models are outside this iteration.

## Outcome

[PR #92](https://github.com/wx-ys/pynbody-extras/pull/92) merged on 2026-12-22 (`2e8d2aa`). [Verification](handoff.md)

See the [guide](../../volume_rendering.md) and the [runnable AGORA example](../../../examples/render_volume.py).
The same measured volume supplies an integral in physical units and a separate RGB display.
The measured mass check applies to the axis-aligned example with one pixel per cell face.
The cosmological test also checks a transparent weighted rendering against an independent projection.
