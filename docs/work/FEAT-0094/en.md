# FEAT-0094 · Orbital actions, guiding centres and stellar radial migration

## Goal and baseline

Starting from main 34a3f2fb, follow the same stars in physical coordinates and ask which changes persist after controlling for the reference plane and mass model. The symbol locator finds no OrbitalActions, GuidingCentre or RadialMigration. Existing orbit tracks, frequency maps, stellar features and branch timelines supply inputs.

## Acceptance criteria

- [ ] Provide analytic isochrone actions, angles and frequencies and independent spherical quadrature. Support an exact flattened separable reference and opt-in axisymmetric estimates. Compare local separation, adiabatic and integrated-orbit estimates. Test candidate focal lengths on a separate interval after selection and report the coverage of both intervals. Preserve signed azimuthal action, batch identity, units, limits and degeneracies.
- [ ] Test turning points, low angular momentum, high eccentricity, resonance and sampling. Show how to follow a candidate resonant angle over a resolved track. Test both meridional limits at zero azimuthal action in the exact oblate model. Distinguish numerical convergence from the validity of a reference and from phase coverage. Check for hidden coupling inside the turning rectangle, quantify the loss of coverage and repeat the comparison on disjoint controls. Suppress failed estimates and keep partial diagnostics.
- [ ] Share circular-branch inversion with stellar features, support measured rotation curves and retain separate equal-energy and local circularities. Flag ambiguous, unstable, escaping, unresolved and asymmetric cases.
- [ ] Use exact stellar IDs, clocks and Study receipts. Record missing, entering and newly formed stars separately. Keep count and both mass budgets, cohort selection by age, abundance, supplied birth radius or IDs, and radial and guiding-radius matrices. Where birth positions are recorded, compare interpolated centres against intermediate observations and never bridge a gap.
- [ ] Compare R, guiding radius, signed angular momentum and both oscillation actions in fixed and evolving fields. Separate changing axes and field choice with a controlled intermediate measurement. Retain cross terms of the second moments on common support. Keep gaps and support visible without assigning a physical cause from endpoints.
- [ ] Exercise recipe and portable value replay, synthetic limits, actual multi-epoch simulation data, sensitivity and performance. Reintegrate a matched sample in a frozen potential over the measured time interval as a control for phase and action fluctuations. Supply paired documentation, runnable example, benchmarks, focused and full checks, self-review and a PR.

## Design and scope

Use the existing scientific provider and measurement contracts. Keep the native interface, import architecture, graph, storage schema and recorded recipes unchanged. Derive algorithms independently from academic sources. Keep local inputs and particle-level evidence outside version control. No universal third integral, proof of trapping or causal torque inference. Human review remains a separate step.

## Verification

See the handoff for the latest evidence and remaining limits.
