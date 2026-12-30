# FEAT-0097 · Adaptive gravitational potential expansions and accuracy diagnostics

## Context and goal

Start from main dcd09fde and the fixed fits in PR #164. Select a conservative
static field for a specified set of tracers and a declared accuracy budget. A
direct sum tests a finite sample and force law. Measuring the underlying field
requires additional evidence independent of that realization.

## Expected behavior and acceptance criteria

- [x] Add explicit adaptive fitting to the array and calculator workflows. Keep
  the fixed recipes and v1 archives. Expose named target regions, component and
  candidate limits, repeatable cost and error comparisons, the Pareto set,
  unachieved budgets, domain restrictions and held-out diagnostics.
- [x] Vary cusp/core, physical scale, radial and angular orders and symmetry.
  Vary R and z grids, retained modes, angular sampling and direct or tree
  sampling. Share projections, solver and samples only where independent
  calculations agree. Reject overlapping mass selections and report component
  weights, frame, aperture, sampling law and exclusions.
- [x] Estimate paired coefficient covariance, noise and effective counts.
  Preserve raw and filtered weights, protected modes, significance, seed and
  rule. Check bootstrap and independent draws, weak m=1 and m=2 amplitudes
  and phases, triaxiality, thin disks, cusp, core and compound potentials.
- [x] Quantify reference error, vector and component residuals, directions,
  zeros, torque, spatial coverage, mass and derivative consistency. Keep
  finite-N, softening and smooth-field interpretations distinct. Support
  tidal tensors from the fitted field and downstream quality screening.
- [x] Compare trajectory phase, orbital lines and resonance stability across
  potentials, integration steps and durations, including the 1 versus 1.01
  oscillator. Exercise stellar circularity, decomposition and pinned
  Pipeline and Study replay. Preserve fixed-basis comparisons across snapshots.
- [x] Profile projection, basis evaluation, grid sampling, splines, compilation,
  single and batched fields, and integration at 10^4, 10^5 and 10^6 sources.
  Verify costs, memory and accuracy against independent controls. Exercise
  local simulations without publishing their data. Supply bilingual guides,
  research decision, runnable example, benchmarks, full checks and review PR.

## Design and verification

Reuse the existing gravity solver, harmonic and integration kernels, measured
values, calculator signatures and trusted store. Test the simplest failing
cases first, then numerical convergence and the repository checks. Require
evidence before extending native code or introducing a different basis.
No live evolution or inference of trapping or chaos. Human review is pending.

## Solver calibration and stability boundaries

For an explicit `reference_theta="auto"`, choose the reference opening on
the selection audit alone. Small samples use direct summation. At larger N
try decreasing openings with independent force and optional torque limits,
retain the trials and fall back to direct if none passes. Recheck the
chosen reference separately on held-out regions. A failed validation
cannot trigger a new choice. Reuse grid coordinates across mass draws
and solver settings, with only one gravity query per height on the axis.
Report signed and absolute normalized relations across repeated frequency
maps. Reject comparisons in different declared frames.

For a mass at the exact origin with a single Plummer softening, validate
the exact softened monopole against individual summation. Reject this
shortcut for displaced sources, nonuniform lengths or a different kernel.

For an adaptive field, distinguish the sample coverage of tracer positions,
matched circular orbits and tidal stencils. Preserve the physical feature
validity test and expose extra flags for scientific screening.

Do not certify forces at the exact origin of a Hernquist component using
the conventional zero radial vector. Preserve the potential there.
A relative harmonic limit must account for all measured rings,
including a nonzero residual without a reference scale. Keep the absolute
errors and permit a physical force floor for this case.

Under a tight term cap, include higher radial orders with lmax=0 at
the matched scale. Test double power laws with slopes between the
reference profiles and steeper cusps. Validate the supported radial
interval and report inner failures and density errors separately.

On complete uniform rings, distinguish tangential power outside the
supported azimuthal orders from errors within those orders. Report the
discrete minimum RMS across possible orders. Verify it by direct least
squares. It must never act as a bound on P95 or unsampled positions.

## Resolving localized azimuthal structure

An analytic off-centre softened source can yield a vector P95 under 3%
and a tangential P95 over 75% at the current ceiling of m=32. Support
explicit orders through 128 when the sampling permits, using the existing
spline and native recurrence. Keep previous defaults and the automatic
menu. Include the full band in protection and resolution diagnostics.
Limit temporary allocations in the NumPy evaluator. Require convergence
on independent angles and off-knot positions, native parity, bounded
memory and time measurements before recommending high orders.

## Candidate and coefficient budgets

When a total coefficient cap rules out some scheduled combinations, use
the remaining candidate slots for distinct feasible sums. If the number
of affordable combinations is within the search budget, evaluate them
all without enumerating a potentially huge Cartesian product. Preserve
the original schedule for searches without a coefficient cap. Verify a
five-component example where only one component carries a weak torque.

## Review evidence

The [guide](../../adaptive_potential.md) gives the entry points and sampling
rules. The [validation report](../../adaptive_validation.md) includes the
failures, measured costs, replication commands and limits of the analytic
controls. Independent checks also covered composite v1 archives in both
directions against dcd09fde, selection and validation replay, and installed
core operation. The stored field, fit settings and the sampled accuracy
decision can be inspected separately.

Private feasibility checks included direct integration in a frozen field,
comparison of stellar circularities with independently averaged circular
orbits, and separate changes in radial, vertical and angular resolution.
A failed validation remains a failure. A later experiment with stricter
selection criteria used fresh validation positions. Numerical results and
source data stay local. The checks support the bounded static workflow.
Review [ADR-089](../../adr/0089-adaptive-expansion.md) before merge.

## Integration with FEAT-0095

The updated main at f35bdbae prepares a field once across library batches.
With two circular starts, reducing the measured track withheld a family
outside the sampled region. Batched integration classified both, even
when the fit itself failed. Carry the detached decision through preparation
and library storage. Test coverage on all saved positions before reducing
the time sample. Check agreement between the two paths, multiple workers
and the graph postprocessor. Keep numerical validity separate from the
scientific screen. Report coverage of matched circles when available.

Two nonbinding tangential budgets can yield identical accelerations and
worst errors. Track reductions must still distinguish their declared
settings, including softening arrays, filtering, goals and validation
limits. Avoid retaining source rows or hashing the projection statistics
for each batch.
