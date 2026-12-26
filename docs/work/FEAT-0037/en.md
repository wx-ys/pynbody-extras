# FEAT-0037 · Measure galaxy environments, abundances, structure and spectral diagnostics

[中文](zh-CN.md) · [Verification](handoff.md)

## Acceptance criteria

- [x] Measure abundance gradients, age trends and metal budgets.
- [x] Measure baryon retention, pressure support, hydrostatic mass and cooling relative to free fall.
- [x] Sample ambient gas and ram pressure along satellite orbits and compare with disk restoring pressure.
- [x] Measure neighbour distances, overdensity and gas peak offsets. Select rotated ellipsoids.
- [x] Build position-position-velocity cubes, broaden lines, extract spectra and position-velocity diagrams, and export data.
- [x] Integrate finite lines of sight through smoothing kernels and retain velocity information.
- [x] Segment images and group particles with hierarchical thresholds and optional binding diagnostics.
- [x] Measure Mach numbers, local velocity gradients and velocity structure functions.
- [x] Integrate explicit spectral tables, predict energy and photon luminosity in multiple bands and compare hardness.
- [x] Measure magnetic pressure, plasma beta, Alfvén Mach number, dispersion and rotation measures.
- [x] Check analytic limits, physical units, selection, replay, portable results and the full local suite.

## Scope

Use existing property, filter, bin, observation and storage contracts. Preserve runtime, schema and dependencies. Keep spectral data and physical conventions explicit.

## Outcome

[PR #78](https://github.com/wx-ys/pynbody-extras/pull/78) merged on 2026-12-20 (`90c3031`). [Verification](handoff.md)

The [worked examples](../../environments_and_spectra.md) cover all ten measurements. The [verification record](handoff.md) includes analytic limits, replay and real-snapshot checks.
