# FEAT-0090 · Stellar kinematic decomposition and particle histories

## Context and goal

The requested workflow starts from main 417a7ec. Smooth potentials and orbit diagnostics exist. Looking up StellarDecomposition returns no source. Measure stars in a common field, separate inference from interpretation and follow their IDs across epochs.

## Expected behavior and acceptance criteria

- [ ] Fit a centred field to the active mass budget before restricting stellar targets. Accept an explicit model, centre, velocity, axis and selection. Keep physical units, exact IDs, the energy-matched circular orbit and the local circular-speed approximation distinct. Diagnose missing coverage, ambiguous roots, escape, asymmetry and weak spin.
- [ ] Implement circularity cuts, mirrored circularity, joint energy mirroring, an energy split with mirrored circularity, and fixed or automatically selected weighted full-covariance mixtures. Test the per-star modified BIC, physical grouping, uncertain or absent components and deterministic replay and explicit outlier rejection. Isolate the random stream for each Gaussian count so a fixed-count fit can replay the selected candidate. Retain restart diagnostics. Test agreement of physical labels between three default initializations at the selected count, separately from posterior confidence. Verify adaptive orbit integration on eccentric tracers.
- [ ] Check cancellation with an unsigned pole tensor and a two-cone classifier. Permit custom membership results in the same contract. Compare optimized and centred EM and retain exact formation boundaries at stored precision.
- [ ] Reuse selections for component mass, shape, density, populations, velocities and harmonics. Check bars, tilted and opposite rotation, radial motion and orbit diagnostics. Leave model-dependent labels out of global particle recipes.
- [ ] Align names, statistical clusters and exact IDs across snapshots. Persist complete histories, study receipts, gaps, masses at both ends, missing and entering IDs and independently dated births. Separate changes of classifier from possible physical changes. Replay saved fixed decisions on their own measured rows before assigning evidence. Support filtering shared IDs by the weaker of the two observed initialization agreement fractions without altering any budget. Preserve missing agreement distinctly from unanimity. Budget endpoint masses by evidence category, reject inconsistent birth dates and support an explicit tilt limit. Require independent evidence to count confirmed transfers.
- [ ] Exercise the calculator, postprocessor, pipeline, portable result store, branch study and local multi-family simulation data. Supply numerical and performance evidence, paired guides, focused and full tests and a separate PR.

## Design notes and non-goals

Use existing extension points, numerical layers and detached measurements. Share named orbital units and the same orthonormal basis with torque and camera code. Verify that the branch introduces no cross-package private imports. No new graph, reader, native solver or dependency. Follow the papers independently. Do not infer orbit families from statistical clusters or publish private input data. Integration into main requires separate review.

## Test plan and outcome

Check analytic fields, planted populations, counterexamples, identity and conservation, then run integration checks, all markers and current release checks. Record outcomes in the handoff.
