# FEAT-0042 · Measure projected observables, magnetic geometry, flows and conditional statistics

[中文](zh-CN.md) · [Verification](handoff.md)

## Acceptance criteria

- [x] Convert rest-frame band results into observed fluxes and angular surface brightness. Check apertures, absorption paths and survey volumes.
- [x] Measure weak lensing maps and profiles. Check the enclosed mass, foreground sources and two-redshift distances independently.
- [x] Resolve cylindrical magnetic components in a specified disc frame and compute cosmic ray pressure from a stated equation of state.
- [x] Trace vector fields in both directions with scalar samples, coverage, periodic crossings and termination reasons.
- [x] Traverse finite grid rays in order and integrate oblique views with physical depths.
- [x] Summarize shock flags and normalized dissipation, and test candidate jumps without counting flagged elements as independent shocks.
- [x] Reuse the velocity spectrum to analyze density-weighted modes and account for the reference velocity and zero mode.
- [x] Sample fields at common extrema and compute conditional fractions and weighted cumulative means from additive bins.
- [x] Exercise analytic limits, unit conversions, replay, documented examples and the local full suite.

## Scope

Reuse the scientific property, bin and postprocessor contracts. Preserve calculation, storage, native and import boundaries.

## Outcome

[PR #82](https://github.com/wx-ys/pynbody-extras/pull/82) merged on 2026-12-20 (`6f21ef0`). [Verification](handoff.md)

The [analysis guide](../../observations_and_flows.md) covers eight groups of measurements with nine executable blocks. See the [verification record](handoff.md) for 96 new cases and physical assumptions.
