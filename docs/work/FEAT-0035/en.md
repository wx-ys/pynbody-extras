# FEAT-0035 · Measure hot gas, projected signals, recycling and merger histories

[中文](zh-CN.md) · [Verification](handoff.md)

## Acceptance criteria

- [x] Measure gas mass, volume, phase fractions, temperature, entropy proxy, emission measure and optional cooling time by shell and temperature phase. Use supplied physical fields with explicit units.
- [x] Integrate band X-ray luminosity and thermal and kinetic SZ signals over physical pixels. Verify normalization, orientation, line-of-sight sign and empty pixels.
- [x] Sample stable IDs and reconstruct trajectories with per-frame coverage. Record repeated ejections, returns, unresolved intervals and event timing bounds for fixed or changing apertures.
- [x] Identify mergers from recorded SubLink links. Compare scalar measurements before and after events with units, selected intervals, coverage and provenance. Never infer a merger from row order or interpolate missing measurements.
- [x] Exercise recipe replay, detached results, real-data checks where supported, analytic examples and the full local suite.

## Scope

Use existing calculators, gas and radial helpers, grid geometry, ID matching, tree traversal and detached StudyTable timelines. No database schema change, automatic data download for emission models or additional runtime dependency.

## Outcome

[PR #75](https://github.com/wx-ys/pynbody-extras/pull/75) merged on 2026-12-20 (`e267b4d`). [Verification](handoff.md)

The [guide](../../gas_and_histories.md) combines `CGMProfile`, `RadialTransport`
and `GasProjection` and walks through `ParticleSample`, `particle_trajectories`,
`threshold_crossings` and `merger_changes`. The [verification record](handoff.md)
describes the controlled inputs, limitations and local tests.
