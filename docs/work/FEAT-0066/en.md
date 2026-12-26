# FEAT-0066 · Explore, record and replay camera-aware scientific observations

[简体中文](zh-CN.md) · [Issue #114](https://github.com/wx-ys/pynbody-extras/issues/114) · [Decision](../../adr/0055-interactive-observations.md)

## Goal

Move a camera over measured data, inspect features quickly and reproduce a selected full observation with existing scientific recipes. Keep plotting state, sampling and optional graphics hardware independent of measurement identity.

## Acceptance criteria

- [x] P0. Resolve named vector components at the current pose. Preserve old scalar recipes, units and weighted moments. Display registered maps on a bivariate scale with robust automatic bounds.
- [x] P1. Rotate, pan, zoom and refocus a camera in a Matplotlib session. Budget preview resolution, refine when idle and export only full observations.
- [x] P2. Link poses selectively, bookmark, record and replay versioned settings with an explicit source. Reuse camera paths.
- [x] P3. Reuse neighbourhood geometry across compatible SPH fields within bounded slabs. Provide seeded spatial sampling and support-aware queries.
- [x] P4. Support optional WebGPU previews, first threshold surface entry, depth shading and linear HDR colour with NumPy references. Forward the gpu extra through both distributions.
- [x] The documented explorer command must start on Windows with the default GBK code page and no PYTHONUTF8 setting. Keep the selected environment, CLI arguments and exit status. Leave the parent shell and installed packages unchanged.

## Verification

Exercise analytical distributions, changing views, replay, callbacks, numerical fallbacks and optional imports. Record timed controls and device availability. Run repository checks and the full suite.

## Outcome

[PR #115](https://github.com/wx-ys/pynbody-extras/pull/115) merged on 2026-12-23 (`2c263a2`). [Verification](handoff.md)

The [exploration guide](../../interactive_observations.md) and [example](../../../examples/viz_explore.py) use the same View, Scene, CameraPath and Observation as the existing batch workflow. The scalar encoding stays at v1. Only requests with vector declarations use v2. A recorded exploration has its own version and requires either the original input or a pinned database reference.

- Compared the six [AREPO maps](../../../examples/viz_arepo.py) with the manual projection in eeecbcc for 644 sites in a 22 kpc cube at 161 × 161. For normals (0, 0, 1), (1, −2, 3) and (0, 0, −1), units, column and peak depth matched. The largest absolute difference across velocity and dispersion maps was 7.11 × 10⁻¹⁴ km/s.
- Exporting and replaying a 161 × 161 inclined disc produced byte-identical PNGs on the same system. An offscreen TkAgg event loop refined an 8 × 8 preview after two camera changes. The resulting 32 × 32 map matched an independent observation.
- [SPH controls](../../particle_previews.md) preserved every pixel and unit with six pair builds in place of thirty. Batching increased the traced peak for the native example. [Device results](../../preview_effects.md) include slower GPU cases. Device calculations are for display only.
- [Vector components](../../vector_views.md) and [threshold fields](../../threshold_surfaces.md) require constant samples per segment. Surface lighting uses orthographic geometry. Interactive measurements are synchronous.
