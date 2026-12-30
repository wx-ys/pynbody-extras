# FEAT-0098: Unified isolated and periodic gravity solvers

## Context

Isolated direct and Barnes–Hut calculations already share an owning octree,
Cartesian moments and particle kernels. Explicit row exclusion and target
lengths currently reach forces only. A nearest image omits the rest of the
periodic Green function. Repeated tests of a fixed field should reuse its
construction, including FFT work.

## Goal

Evaluate potential, acceleration and optional tidal tensor on particles or
arbitrary points through one gravity contract, from small reference sums
to large approximate fields. Preserve the current API and total units.

## Expected behavior

Use G = 1 for numerical arrays. Convert all snapshot lengths in one context
and return physical units. Keep isolated and nearest-image results distinct
from the mean-subtracted periodic Poisson solution. A periodic box represents
the supplied distribution, including intentionally modelled components.
Never infer the missing mass of a cutout. Exclude only the identified
particle's central interaction. Use the maximum of both softening lengths.
Reject unsupported combinations and report the effective numerical choices.
A prepared snapshot field must retain the original sources, units and
conversion context. Do not silently drop a mask or an imaginary part.
Joint direct and isolated tree evaluation must preserve pair laws and the
individual sums’ accumulation order. Share accepted cells, moments and
radial factors. Verify the same roundoff with and without joint
outputs on compilers that can contract multiply-adds. Reorder
independent targets only. Treat explicit worker
counts as upper limits. Check the new orbit library on a prepared field,
including launch identity and the effect of splitting tracer batches.
The identity must distinguish physical particle sources and numerical
laws even when a caller repeats the same optional label. Normalize
units before fingerprinting and keep opaque callbacks compatible.
Convert local patch geometry at both the snapshot and orbit boundaries.
Support the existing unit-string convention for scalar lengths.
Validate fixed P³M sources once. Subsequent queries must visit only target
metadata and neighbouring source cells. Preserve physical row identity,
the within-target sum and raw separations across the periodic seam.
Share target scheduling across isolated and screened point walks.
A native tree self query must check all row identities, locations and
softening lengths before reusing the source geometry as a receiver.
Resolve distinct positions separated by less than the spacing of a box
length, even across opposing faces. Preserve singularities at true
coincidences and the established nearest-image half-box convention.
Resolve the direction when the rounded displacement alone appears tied.
Changing a torque origin may change the lever and its image. Keep the
periodic force field, mesh phase and measured force errors fixed. Use a
common unwrapped chart for isolated trees on compact selections.
Reuse the cylindrical grid sampler introduced with adaptive fields. Keep
the signature and component layout of the legacy implicit sampler at
order 3, including positive opening angles. Record explicit methods and
nondefault orders in both recipes and models. Retain independent shell
checks, validation decisions and the adaptive quality archive. Resolve new
native kernels through the dependency owner when selected. Missing symbols
in an older build must produce a rebuild diagnostic without disabling
existing methods. Share FFT axes and grid batches through named kernel
contracts. Check private imports against the integration revision.

Preserve periodic mesh phases and short-pair membership when a grid
origin, compact source cloud or probe is represented many periods away.
Check the representable inputs against independently reduced coordinates.
Keep the isolated domain test and the common in-box path unchanged.
Bound grid sampling and diagonal scratch space without splitting the
receiver tree or changing the symmetric self walk.

For fixed-source orbit probes offer an opt-in cubic mesh potential with
analytic first and second target derivatives. Compare force errors and
gradient consistency separately. Retain the default antisymmetric mesh
force. Remove the mesh diagonal with the source weights held fixed and
state the different momentum properties of these two gradient choices.

Use the same source selection, solver settings and diagnostics for the
tensor virial and torque measurements introduced on the integration base.
A periodic solve may draw its sources from the full box, but the receivers
must occupy a compact chart for a tensor virial moment. Check the actual
ID subset on replay. Preserve the common-chart rule for nearest images,
the unwrapped fixed gas volume and the restrictions on histories.
Keep archived torque results without solver diagnostics readable.
Preserve the relative order of the original torque parameters. Insert only
keyword-only mesh controls with the other solver settings. Version 2 must
separate new force recipes from the original unversioned keys. Verify
rejection of old recipe keys alongside replay of new keys.

## Non-goals

Cosmological time integration, inference of exterior mass, GPU dependencies,
and a change to the default boundary or physical definition of binding.

## Acceptance criteria

- [x] Share targets, units, field preparation, validation, chunking, threads,
  diagnostics and fixed-source reuse across direct, tree and new solvers.
- [x] Converge independent real and reciprocal Ewald sums, including the
  background, finite self term, nearby softening and periodic images.
  Investigate periodic tree corrections and force consistency. Offer
  compensated reference sums for small high-contrast samples and test
  weak residual forces under source permutations.
- [x] Test conservative NGP, CIC and TSC, window and alias control, spectral
  and discrete operators, Nyquist modes, linear superposition, streaming
  and mesh memory. Separate isolated convolution from periodic Poisson.
  Scan angular and interpolation errors through the force transition.
  Test the scalar-grid derivatives against independent neighbours, finite
  differences, phase-dependent self removal and a fixed orbit field.
- [x] Match Gaussian long range to a common short potential and its
  derivatives. Compare local direct neighbours, tree and multipole walks
  against Ewald. Use a fixed, guarded P³M refinement on clustered samples.
  Check the transition, zero mode, memory budget and paired force symmetry.
- [x] Implement isolated dual-tree FMM including genuine local expansions.
  Check mutual forces, adaptive acceptance and accuracy vs cost. Explore
  FMM with a mesh and with periodic sums without a mesh. Test periodic
  translations at fixed receiver geometry. Assess changes of target
  batching against the reference and document a fixed-centre option.
  Allow an independent target leaf capacity for sparse external probes.
  Preserve the source tree and unblocked self results. Verify reduced
  translations against full local expansions at a singleton receiver.
- [x] Integrate torque, tensor virial analysis, binding, rotation curves,
  fixed fields and orbits. Independently recover the symmetric force
  moment and torque by straining the receiver rows in the total energy.
  Test recipe identity, optional extension loading, examples and both
  language guides. Recheck the rotating orbit example on Linux and macOS
  at its existing physical targets and first-order stopping test. Record
  a native decision for human review.
- [x] Measure build, warm and all-particle costs, peak memory and scaling
  at 10³–10⁶ sources where feasible. Compare only matched physics and
  report tails, cancellation, gradients, momentum and error–cost curves.
  Freeze selected settings and retest on independent realizations to
  measure how often an empirical accuracy threshold transfers. Compare
  sampled full evaluations and arbitrary probes separately.

## Design notes

Follow [ADR-088](../../adr/0088-gravity-solvers.md). Retain the existing
array and tree owners. Stage reference, mesh, split and multipole work in
separate testable commits. Prefer a documented limit over a false guarantee.

## Test plan

Use analytic pairs, uniform and Plummer spheres, cubic lattices and Fourier
modes, seams, random and clustered samples, unequal masses, mixed lengths,
and repeated targets. Run focused tests, native tests, check and test-all.
Record failures, measurement scope and outstanding review in the handoff.

## Outcome and next step

[PR #186](https://github.com/wx-ys/pynbody-extras/pull/186) keeps isolated
tree gravity as the default. The [solver guide](../../../pynbodyext/gravity/README.md)
documents the cubic periodic model, central exclusion, physical conversion
and fixed fields. The [example](../../../examples/gravity_solvers.py) compares
each particle method against its own boundary reference and checks the mesh
with a density wave. [Measurements](../../../benchmarks/gravity.md) include
the limits of sampled accuracy and the cost of sparse and full queries.

At `8d4c7f95` the branch incorporates the tensor virial measurements
from #187. All five PR jobs and nine compatibility jobs passed. The full
Windows run with pandas passed 10,375 tests. The full Linux run with
pandas passed 10,367 with eight optional WebGPU skips. A subsequent
[test](../../../tests/test_gravity_virial.py) uses energy differences under affine
deformations to verify the force moments for three boundary and kernel
combinations.
See the [handoff](handoff.md) for commands, initial failures and limits.

Review the physical conventions and native implementation in ADR-088.
Check the bounds on acceleration, the effect of receiver grouping on FMM
and the persisted measurement identities. Human review is pending.
GPU backends, evolving sources and automatic nested refinements remain
outside this implementation.
