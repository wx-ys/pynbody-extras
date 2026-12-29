# FEAT-0090 · Stellar kinematic decomposition and particle histories

## Context and goal

The requested workflow starts from main 417a7ec. Smooth potentials and orbit diagnostics exist. Looking up StellarDecomposition returns no source. Measure stars in a common field, separate inference from interpretation and follow their IDs across epochs.

## Expected behavior and acceptance criteria

- [x] Fit a centred field to the active mass budget before restricting stellar targets. Accept an explicit model, centre, velocity, axis and selection. Keep physical units, exact IDs, the energy-matched circular orbit and the local circular-speed approximation distinct. Diagnose missing coverage, ambiguous roots, escape, asymmetry and weak spin.
- [x] Implement circularity cuts, mirrored circularity, joint energy mirroring, an energy split with mirrored circularity, and fixed or automatically selected weighted full-covariance mixtures. Test the per-star modified BIC, physical grouping, uncertain or absent components and deterministic replay and explicit outlier rejection. Isolate the random stream for each Gaussian count so a fixed-count fit can replay the selected candidate. Retain restart diagnostics. Test agreement of physical labels between three default initializations at the selected count, separately from posterior confidence. Verify adaptive orbit integration on eccentric tracers.
- [x] Check cancellation with an unsigned pole tensor and a two-cone classifier. Permit custom membership results in the same contract. Compare optimized and centred EM and retain exact formation boundaries at stored precision.
- [x] Reuse selections for component mass, shape, density, populations, velocities and harmonics. Check bars, tilted and opposite rotation, radial motion and orbit diagnostics. Leave model-dependent labels out of global particle recipes.
- [x] Align names, statistical clusters and exact IDs across snapshots. Persist complete histories, study receipts, gaps, masses at both ends, missing and entering IDs and independently dated births. Separate changes of classifier from possible physical changes. Replay saved fixed decisions on their own measured rows before assigning evidence. Support filtering shared IDs by the weaker of the two observed initialization agreement fractions without altering any budget. Preserve missing agreement distinctly from unanimity. Budget endpoint masses by evidence category, reject inconsistent birth dates and support an explicit tilt limit. Require independent evidence to count confirmed transfers.
- [x] Exercise the calculator, postprocessor, pipeline, portable result store, branch study and local multi-family simulation data. Supply numerical and performance evidence, paired guides, focused and full tests and a separate PR.
- [x] Preserve wide particle identifiers in downstream grid projections on every platform. Reject nonfinite or out-of-range float conversions before comparing recovered integers. Retain compatible integer fills and exactly representable powers of two.
- [x] Use the same numerical harmonics for measured grids and detached stars. Report local phase coherence and sampling limits on two radial grids without identifying orbit families. Verify repeated measurements in a reversible plane using the existing geometric basis without scientific module calls.

## Design notes and non-goals

Use existing extension points, numerical layers and detached measurements. Share named orbital units and the same orthonormal basis with torque and camera code. Verify that the branch introduces no cross-package private imports. No new graph, reader, native solver or dependency. Follow the papers independently. Do not infer orbit families from statistical clusters or publish private input data. Integration into main requires separate review.

## Test plan and outcome

PR [#179](https://github.com/wx-ys/pynbody-extras/pull/179) is ready for scientific and API review. The paired guides, ADR-082, runnable example and benchmark document the accepted conventions. The branch leaves the main worktree and pinned results unchanged.

The analytic comparison on 20,000 tracers gave a maximum relative circular angular momentum error of 6.04 × 10⁻⁸. The optimized and centred EM posteriors differed by at most 1.07 × 10⁻¹³. All 91 stellar tests passed as part of a wider set of 627 cases. The fast suite passed 9,399 cases with 11 optional skips and 74 deselections. The complete suite with optional table support passed 9,484 cases without skips. The handoff records commands, performance, the wide-integer fix after extended compatibility testing and the correction to the local rotation check.

Reopening the local multi-family samples reproduced the measured coordinates and identifiers. The radial phase checks retained the same labels, statistical and physical probabilities and initialization agreement. Independently verified the two annular grids and restored the timeline and individual fits in new processes. Both endpoint mass identities closed to within 2 × 10⁻¹⁴ of the respective total on the tested sequence. Different initializations can converge to different physical labels. Treat a frozen-classifier change as a candidate and require independent verification for transfer. The field, tracer selection, temporal sampling and reference axis remain scientific choices. Human review is pending.
