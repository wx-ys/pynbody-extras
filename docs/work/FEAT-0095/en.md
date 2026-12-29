# FEAT-0095 · Schwarzschild orbit libraries and fixed-potential stellar dynamics

[简体中文](zh-CN.md)

## Context and goal

At the initial baseline 34a3f2fb, OrbitIntegration and ProjectedKinematics operate on individual tracks or live particles. Locating OrbitLibrary returns no source. Connect measured potentials, test particles, frequency evidence, stellar features and projections to infer a discrete distribution in an assumed field. Use the updated main dcd09fde for delivery and regenerate the shared inventories there.

## Acceptance criteria

- [ ] Reuse detached spherical, disc and triaxial expansions, callbacks, the existing integrator and frequency analysis. Use one rigid rotation, E or Jacobi drift, physical units, durations, sample cadence, cycle estimates, coverage and explicit failure reasons. Verify independently with analytic orbits.
- [ ] Accept centred snapshot rows with exact ID provenance and systematic starts at chosen energy or Jacobi integral, with optional axial angular momentum, dithering, duplicates and symmetry controls. Never infer unmeasured reversed trajectories in rotating or asymmetric fields. Retain ambiguous family evidence.
- [ ] Integrate in batches and reuse timed occupation samples across views. Full tracks are optional. Build sparse unit contributions for 3D mass or light, velocity moments, projected flux, signed LOS moments, histograms and population tags. Preserve field losses, PSF and velocity limits, camera, column identities and units. Compare with independent particle targets.
- [ ] Assemble hard equalities, totals and soft data including covariance, with explicit mass-to-light scaling. Fit nonnegative weights, test infeasibility, custom constraints, solvers and regularization. Propagate actual moment uncertainties and correlations. Reject unsupported Gaussian-fit interpretations. Mix raw quantities before computing ratios.
- [ ] Report residuals, coverage, rank, degeneracies, weight sensitivity, orbital distributions, candidate family fractions and feasible ranges. Replay and resample the inferred distribution independently of particle identities. Exercise alternative priors, sampling and durations. Show maps and comparisons through the existing display interfaces.
- [ ] Save and reload numerical results, including chunked storage and streamed constraints. Distinguish signatures across assumptions. Exercise pipeline interoperability. Measure integration, accumulation, optimization, storage and memory for 1,000, 10,000 and 100,000 orbits as resources permit. Keep a portable path and justify any native change with measurements.
- [ ] Deliver paired scientific and performance guides, references, a runnable example, numerical tests, integration and full checks, an implementation and reuse inventory and a PR for review.

## Scope and evidence

Follow the existing analysis, kernel, product and visualization boundaries. Review the scientific and API decisions before merging. No new gravity solver, grid system, observational spectral fitter or claim of uniqueness, potential self-consistency or stability. Use synthetic controls for public evidence. Keep local simulation inputs and detailed results private.
