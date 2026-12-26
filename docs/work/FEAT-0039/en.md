# FEAT-0039 · Extend simulation measurements for stars, gas, catalogues and spectra

[中文](zh-CN.md) · [Verification](handoff.md)

## Scope

Reuse existing calculators, source postprocessors and detached arrays. Keep the engine, database, native code and dependencies unchanged. Model inputs and the observer frame must be explicit.

## Acceptance criteria

- [x] Measure multi-band stellar light radii, concentration, colours and image isophotes with explicit geometry.
- [x] Integrate X-ray and SZ maps over physical apertures and measure centre offsets.
- [x] Compare gas cooling to free fall using all enclosed mass and explicit boundary conventions.
- [x] Separate wind directions, signed mass fluxes, momentum rates and weighted velocity percentiles.
- [x] Look up particle membership and quantify low-resolution contamination.
- [x] Match catalogues via shared IDs or versioned associations, retaining ties and missing objects.
- [x] Measure black-hole accretion, Eddington ratios and instantaneous feedback power alongside magnetic diagnostics.
- [x] Measure equivalent widths and velocity intervals on irregular spectra, and column-density distributions with known absorption paths.
- [x] Recompute self-gravity and bulk motion to unbind a selected candidate iteratively.
- [x] Join tracer parents in an explicit frame. Measure periodic pairs, neighbour red fractions, directional gas boundaries, periodic velocity energy spectra and absorption profiles using existing arrays.
- [x] Reject incompatible definitions when stacking measured profiles, including different band order, gas directions and free-fall conventions.

## Verification

Check independent formulae, units, masks, boundaries, conservation, numerical precision, replay and local snapshots. Run the fast and complete suites.

See the [five executable examples](../../simulation_measurements.md) for the inputs, conventions and interpretation.

## Outcome

The [measurement guide](../../simulation_measurements.md) records the stellar, gas, catalogue and spectral measurements and their input requirements.

[PR #79](https://github.com/wx-ys/pynbody-extras/pull/79) merged on 2026-12-20 (`413a3ca`). [Verification](handoff.md)
