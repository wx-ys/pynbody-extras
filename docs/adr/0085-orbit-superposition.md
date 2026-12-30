# ADR-085 · Orbit superposition in a fixed potential

[简体中文](0085-orbit-superposition.zh-CN.md) · FEAT-0095 · Proposed for human review

## Decision

Place a detached analysis between the [orbit measurements](0073-snapshot-orbits.md) and the existing camera, bin and display APIs. A postprocessor consumes a measured track. A direct batch path prepares the field once, delegates integration to the same engine and reduces the resulting tracks. Both paths share one reduction. Do not persist callbacks or add a new graph node type. Retain physical starts, column order, field and integration identity, invariant errors and the sampling rule. Numerical products use the portable measurement contract. Large phase samples may live in a chunked file.

Use positions in the figure axes. Rotate the inertial velocity components into those axes for an observation made at one orientation. Only the time derivative in the rotating frame subtracts the pattern velocity. In a rotating field use the Jacobi integral and treat initial axial angular momentum as a launch coordinate. Integrate every requested start. Do not infer reverse circulation from spatial symmetry. Exclude failed columns from fits without erasing their provenance.

Approximate the time measure by trapezoidal quadrature on the saved clock. Allow a bounded stratified representation for reprojection, retaining its sampling uncertainty. Each orbit contributes one unit **before** detector cuts. Preserve missing weight. Use explicit mass per unit light for every luminosity constraint on a mass solution. Mix raw moments and velocity channels linearly, including the PSF. Compute dispersions and population means after combining. The stellar classification in [ADR-082](0082-stellar-decomposition.md) can provide initial conditions but cannot assign an orbit's fitted weight to its progenitor.

## Consequences

Store reusable sparse blocks with an ordered column identity. Keep hard constraints separate from whitened residuals and regularization. Compare feasible ranges and predictions across different assumptions. A finite library can be incomplete, and a regularization preference can hide exact degeneracies. Matching data in a fixed field establishes neither gravitational self-consistency nor collisionless stability. A time-dependent live field, deprojection, spectra and a search over potentials remain separate analyses.

Review the frame, solver, persistence and public postprocessor contracts before integration.
