# FEAT-0041 · Measure gas histories, cloud stability, local forces and surface transport

[中文](zh-CN.md) · [Verification](handoff.md)

## Acceptance criteria

- [x] Convert explicit species, electron and signed cooling conventions into physical inputs shared by existing gas measurements. Preserve direct field reads and the original snapshot.
- [x] Sample external fields for multiple trajectories by frame, retaining coverage and missing data. Measure phase residence, transitions and time-integrated ram pressure.
- [x] Measure thermal or turbulent Jeans scales, spatial and mass resolution, and unresolved mass fractions.
- [x] Build particle and grid clump catalogues with physical summaries, original hierarchy, selection flags and rejection reasons.
- [x] Share local gradient fits for pressure support residuals and separate baroclinic, compressive and stretching contributions to vorticity.
- [x] Measure scalar statistics, arbitrary vector flux and advective transport on oriented surfaces. Retain units, signs and area coverage.
- [x] Check analytic limits, physical units, replay, examples and the full local suite.

## Scope

Reuse particle selections, bins, pipelines and detached results. Preserve the engine, database, import layers and native interfaces.

## Outcome

[PR #81](https://github.com/wx-ys/pynbody-extras/pull/81) merged on 2026-12-20 (`32ee8de`). [Verification](handoff.md)

The [gas analysis guide](../../gas_dynamics.md) runs from raw fields through a planar flux check. The six new test files cover 90 cases. See the [verification record](handoff.md) for scope and limits.
