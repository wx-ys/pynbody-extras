# FEAT-0052 · Trace native Voronoi gradients, stars and time sequences

[中文](zh-CN.md) · [Decision](../../adr/0041-evolving-volume-scenes.md) · [Verification](handoff.md)

## Goal

Use the [existing rendering model](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0051/en.md) for direct native
cell crossings, linear fields, multiple snapshots and attenuated stellar light.

## Acceptance criteria

- [x] Trace finite and periodic Voronoi rays natively with a Python fallback.
  Check ties, thin cells, data ownership and independent paths.
- [x] Support supplied and fitted gradients with physical units, optional
  limiting, scalar projection and samples within ordered segments.
- [x] Stream actual chronological snapshots through the same camera. Label
  optional linear frame blends separately and bound retained scenes.
- [x] Project stellar sources into the camera. Attenuate only through gas in
  front of each star. Preserve the gas-only path, coverage and transmittance.
- [x] Validate against real gas and stellar data, demonstrate a time sequence,
  and run focused, native, repository and full checks.

## Limits

No star formation model, calibrated stellar spectra, scattering or simulation
state interpolation. Existing measurements remain unchanged by default.

## Outcome

[PR #94](https://github.com/wx-ys/pynbody-extras/pull/94) merged on 2026-12-22 (`d6b6cfd`). [Verification](handoff.md)

The [guide](../../evolving_volumes.md) and [example](../../../examples/evolve_volume.py)
cover one AGORA snapshot and a series of isolated disk snapshots. The
[verification log](handoff.md) records timing, numerical agreement, sensitivity
to gradient limiting and the distinction between snapshots and blends.
