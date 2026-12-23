# FEAT-0066 · Explore, record and replay camera-aware scientific observations

[简体中文](zh-CN.md) · [Issue #114](https://github.com/wx-ys/pynbody-extras/issues/114) · [Decision](../../adr/0055-interactive-observations.md)

## Goal

Move a camera over measured data, inspect features quickly and reproduce a selected full observation with existing scientific recipes. Keep plotting state, sampling and optional graphics hardware independent of measurement identity.

## Acceptance criteria

- [ ] P0. Resolve named vector components at the current pose. Preserve old scalar recipes, units and weighted moments. Display registered maps on a bivariate scale with robust automatic bounds.
- [ ] P1. Rotate, pan, zoom and refocus a camera in a Matplotlib session. Budget preview resolution, refine when idle and export only full observations.
- [ ] P2. Link poses selectively, bookmark, record and replay versioned settings with an explicit source. Reuse camera paths.
- [ ] P3. Reuse neighbourhood geometry across compatible SPH fields within bounded slabs. Provide seeded spatial sampling and support-aware queries.
- [ ] P4. Support optional WebGPU previews, first threshold surface entry, depth shading and linear HDR colour with NumPy references. Forward the gpu extra through both distributions.

## Verification

Exercise analytical distributions, changing views, replay, callbacks, numerical fallbacks and optional imports. Record timed controls and device availability. Run repository checks and the full suite.
