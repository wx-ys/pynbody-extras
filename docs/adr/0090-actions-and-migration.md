# ADR-090 · Actions, circular orbits and migration in explicit reference fields

[简体中文](0090-actions-and-migration.zh-CN.md) · FEAT-0094 · Proposed for review

## Decision

Use existing detached potentials, stellar features, tracks, postprocessors and timelines. A finite-mass analytic component supplies the spherical isochrone and its oblate separable extension in the same units and archive as fitted models. Preserve the potential zero at infinity. Use one signed azimuthal action and separately report the two nonnegative oscillation actions. Canonical phase, quadrature convergence, approximate separation and coverage of an integrated torus need different diagnostics. Keep them separate.

A guiding radius inverts circular angular momentum on a unique stable branch. Use the same branch policy to match circular energy in stellar features. Where the model force changes sign, add inward rings near the zero to avoid losing low-momentum roots. Count competing branches and reject momenta below the resolved edge. Preserve measured gaps and previously stored curves. A sampled speed curve alone cannot establish escape or the energy of an off-plane tracer. A chosen symmetric reference can describe a barred sample only as a model comparison. Do not infer a physical component from any failed inversion.

Match detached targets by unique integer keys across measured epochs. Retain each endpoint mass and all gap reasons. Work relative to the centre and rest velocity measured at each epoch. Repeat measurements with the same reference model and axis, then the same model with the local pole, then the epoch model and pole. Differences between these counterfactuals depend on their order. Report the signed changes and the residual about the guiding radius. Neither a change of action nor proximity to a commensurability establishes a mechanism.

For [adaptive fields](0089-adaptive-expansion.md), keep the original budget and sample bounds separate from solver validity. An orbit can converge in a poorly fitted field. Check target positions, complete guiding circles, equal-energy circles and turning envelopes separately. Projecting coefficients generally changes the field. Carry the original decision as source information only. The projected field needs an independent accuracy assessment.

An axial fit keeps odd zonal terms and can exert a vertical force on its equator. When reflection symmetry is part of the experiment, allow `symmetry="axisymmetric_even"` at fit time. Apply the constraint before selection to measure the error of the same field used for the orbits. Preserve the general axial fit and the default candidate search. Use a two-sided coverage mask to compare only matched IDs meeting a specified force budget in both fields. No geometric screen can establish small action errors near an orbital transition.

An action integral needs one value of the potential at each position. A prepared [particle field](0088-gravity-solvers.md) reports when shared local expansions can depend on other receiver points. Reject this configuration before quadrature. Independent probes still require a smooth field with the declared symmetry. A discrete midplane speed curve can support guiding radii separately. Share the number of azimuths between the measurement and its grid columns, keeping the four cardinal directions as the default. Refining the force solver alone cannot remove angular aliasing. Vary the sampling with the solver fixed and track changes in root availability.

## Consequences

The local separation error can dominate quadrature error, especially near a change of orbital topology. A time series may fail to constrain Fourier modes even with tiny energy errors. A displaced centre or missing predecessor can dominate an apparent migration. Keep input provenance and usable denominators visible. Review numerical limits, angle conventions, reference selection and cohort weights before integration. No new graph node, backend, loader, global particle field or storage protocol is required.
