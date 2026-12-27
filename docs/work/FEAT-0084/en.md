# FEAT-0084: Six-dimensional phase-space density and mixing histories

## Context

Issue #165 asks how the high-density tail changes in a specified set of particles.
Spatial density and velocity-dispersion proxies lose information about distinct
streams at one location.

## Goal

Measure the coarse-grained mass density in six-dimensional phase space and
compare its distribution at multiple epochs with explicit selection and units.

## Expected behavior

Expose a particle calculator, a single-source reduction and a detached history
analysis. Reuse the numerical estimator for physical arrays and batched probes.
Use the same density thresholds at every epoch.

## Non-goals

Inferring a merger, stellar birth, tidal origin or bar trapping from density or
ID absence. Reconstructing fine-grained caustics or certifying irreversibility.

## Acceptance criteria

- [x] Estimate f(x,v) with entropy-driven local geometry, anisotropic kernels,
  physical volume normalization, unequal masses and an effective neighbour count.
- [x] Support controlled metrics, batched queries, explicit self exclusion,
  and diagnostics for insufficient or degenerate support.
- [x] Measure mass and phase volume by density, and excess mass on physical
  thresholds. Check the strict boundary, normalization and high-density tail.
- [x] Retain the largest single-particle fraction of occupied phase volume
  above each threshold, including in histories. Mark empty tails as undefined.
- [x] Reuse particle samples and Study timelines. Preserve exact IDs, missing
  epochs and references. Separate fixed and changing membership, formation
  intervals, tracer weights and actual mass.
- [x] Check calibration against independent sums and analytic distributions,
  calculator sharing, portable replay and multi-epoch local measurements.
- [x] Provide a reproducible example and bilingual guidance on resolution,
  population selection and the limits of dynamical interpretation.

## Design notes

Use numerical kernels for geometry and reductions, established measurement
records for detached data, and independent providers for the two graph nodes.
Leave the graph, store and database interfaces intact. See ADR-074.

## Test plan

Test transformations of units and phase volume, rotation and frame controls,
unequal masses, boundary ties, noise and missing rows. Verify a saved timeline
after closing the database. Check stellar and dark matter populations locally.

## Verification

The [guide](../../phase_space.md) and [example](../../../examples/phase_space.py)
cover sample selection, independent probes, shared calculations and the
eightfold change in volume when all three velocities double. The 53 targeted
tests passed on Python 3.11 and 3.14. They include an analytic Gaussian excess
mass, sheared and multi-scale populations, exact search comparisons, and
saved timelines with missing epochs.

Two local outputs allowed recovery of all 739,903 initial stars and 405,951
initial dark matter particles, including those outside the later aperture.
Restricting both frames to the initial radius lost 23.75% of the dark matter
IDs. At one threshold this even changed the sign of the measured difference.
Direct particle sums reproduced the normalized stellar excess mass on 242
thresholds to within 4 × 10⁻¹⁵. These are measurement controls. The two
outputs do not establish disk destruction or irreversible mixing. A single
low-density star represented 45.7% of the later estimated volume at zero
threshold. The curve and history now expose this sensitivity directly.

An additional two-node Study used 4,096 simulated stars in independently
shuffled row orders. After saving the study and closing the database, the
same 229 orbit candidates reproduced the direct cohort fit at every threshold.
In the common stellar field, the contributions from three disjoint groups
sum to the total excess mass for k = 16, 32 and 64. A satellite selection
tracked all 24,302 initial dark matter members, including 582 reassigned
to the central object in the later catalogue. These independent labels
test selection and bookkeeping. Reassignment alone cannot establish stripping.

At one high threshold, reversible free drift of the initial stars shifted
the estimated excess fraction more than the two observed outputs differed.
The guide includes this phase-volume preserving control so readers can test
the sensitivity of their own measurements to smoothing.

## Outcome

PR #167 adds `PhaseSpaceDensity`, `PhaseSpaceDistribution` and
`PhaseSpaceMixing`. The [guide](../../phase_space.md) covers matched
members, newly formed stars, disjoint contributions to a shared field and
the reversible drift control. The [example](../../../examples/phase_space.py)
checks the physical volume factor and the first appearance of a cohort.
Interpreting orbital trapping still requires independent orbit measurements.
