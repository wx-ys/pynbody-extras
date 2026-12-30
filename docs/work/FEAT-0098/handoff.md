## 2026-12-30 — Codex

- State: in-progress
- Done: reserved FEAT-0098 from main dcd09fde. Reviewed ADR-038 and ADR-075,
  solver and measurement ownership, source layout and existing regression tests.
- Next: extend the shared target metadata to potentials and establish both references.
- Commands: git fetch origin main, git worktree add, uv sync --locked --all-packages --all-extras,
  python scripts/locate.py Gravity, python scripts/new_work_item.py.
- Failing test: new functionality has no baseline implementation.
- Blockers: human review of native architecture required for acceptance.
- Files: docs/work/FEAT-0098, docs/adr/0085-gravity-solvers.md and Chinese pair.
- Env: Windows, CPython 3.11, MSVC.

## 2026-12-30 — Codex, common queries

- State: in-progress
- Done: matched rows, length floors and nearest-image potential share the
  force path. Added prepared fields, optional analytic acceleration gradients
  and one snapshot adapter. The tree currently evaluates requested tides
  by direct pairs and reports this cost.
- Next: Ewald reference and periodic gauge.
- Commands: 243 baseline and 258 updated focused tests passed. MSVC
  standalone core passed after recompiling all changed headers. Gravity
  lint and type checks passed.
- Failing test: the baseline rejected source_indices for potentials and
  box_size in the snapshot adapter. The first catalogue run needed examples
  for the two new records. A stale development object gave a linker error.
- Blockers: native review pending.
- Files: cpp/gravity, cpp/bindings/module.cpp, pynbodyext/gravity, tests/test_gravity_field.py.
- Env: CPython 3.11, MSVC OpenMP. A NumPy prototype for 100,000 uniform
  sources and 64³ cells took 0.60 s for TSC versus 0.04 s for a real FFT
  and four inverse transforms. Periodic neighbour lists plus a scalar
  short-potential loop for 10,000 targets took 3.43 s. A 512-particle
  27-image vectorised real sum took 1.60 s. These single-run profiling
  observations select native loops, without serving as speedup claims.

## 2026-12-30 — Codex, direct periodic reference

- State: in-progress
- Done: real-space image sum and independent reciprocal structure factors,
  finite self subtraction, background, matched targets, mixed compact and
  infinite-support softening. Keep the scale and retained modes in diagnostics.
- Next: shared FFT fields and Gaussian short-range walks.
- Commands: standalone C++ tests including screened derivatives passed.
  The 25 common and Ewald tests passed, including split variation, cubic
  self potential and tidal trace, and an unsplit Fourier–Bessel series.
- Failing test: lint identified a dictionary style issue. The common query
  commit hook saw a concurrent edit to the native tests. A quiet rerun passed.
- Blockers: native review pending.
- Files: cpp/gravity/periodic.*, pynbodyext/gravity/_ewald.py, tests/test_gravity_ewald.py.
- Env: CPython 3.11, Windows OpenMP.

## 2026-12-30 — Codex, particle mesh

- State: in-progress
- Done: native cardinal splines through order four, transpose interpolation
  and phase-dependent self correction. Periodic real FFT and free-space
  padded convolution share particle views. Retain one prepared field per
  choice of mesh and stagger. Build tensor grids only on first use.
- Next: Gaussian split and independent neighbour and tree comparisons.
- Commands: the Ewald increment passed 289 regressions and all commit hooks.
  An additional 4,096-source test changed split scale from 1/12 to 0.144
  box lengths. Maximum differences were 1.46e-14 in potential and 2.36e-14
  in acceleration components at 128 random points in a unit box (mass near one).
  The first 45 mesh, Ewald and common tests, lint, types and standalone native
  checks passed. Expanded checks cover shift averaging and gradient convergence.
- Failing test: none in the first mesh pass.
- Blockers: native review pending.
- Files: cpp/gravity/mesh.*, cpp/bindings/gravity_mesh.hpp,
  pynbodyext/gravity/_mesh.py, tests/test_gravity_mesh.py.
- Env: Windows OpenMP. Four serial native TSC deposits of 100,000 sources
  into a preallocated 64³ array took 0.014–0.040 s. These timings exclude
  coordinate preparation. The net force norm divided by the sum of force
  norms was below 4e-17 for meshes 16³ to 128³.

## 2026-12-30 — Codex, Gaussian split and neighbour sum

- State: in-progress
- Done: the long mesh replaces the reciprocal sum. Apply one screened
  short sum over unique nearby cells. Correct the self response and the
  mean, including the taper deficit. Allow mixed compact supports or one
  common Plummer length. A spatially varying Plummer spectrum needs the
  grouped Ewald reference.
- Next: reuse this split for the hierarchical solvers.
- Commands: the PM increment passed 117 tests and all hooks. All 58
  joint, Ewald, mesh and split tests passed after the taper revision.
  Gravity lint and typing passed. A 185-particle unit cube with a 48³
  staggered PCS mesh gave relative acceleration norm errors of 8.95e-6
  for point masses, 1.37e-5 for mixed splines and 9.15e-6 for Plummer.
- Failing test: at a C² taper join a centred difference of the force
  missed the tidal component by 5.53e-5 for a step of 2e-7. Changed to
  a C³ taper and updated its integral without relaxing the test.
- Blockers: native review pending.
- Files: cpp/gravity/short_range.*, pynbodyext/gravity/_split.py, tests/test_gravity_split.py.
- Env: CPython 3.11, Windows OpenMP.

## 2026-12-30 — Codex, shared tree split and Cartesian translations

- State: in-progress
- Done: retained the existing octree and its cached mass moments. Reuse
  translation monomials and indices. Evaluate screened M2P derivatives on
  periodic images for Tree-Ewald and TreePM. Open across softening branches
  and the taper. Share the reciprocal or mesh backend with each pair sum.
- Next: dual-tree local expansions, then caller integration and validation.
- Commands: the neighbour increment passed 86 tests and all hooks. Standalone
  C++ tests, lint, types and 72 joint field and periodic tests passed.
  A separate comparison saved all potentials and accelerations of 512 points
  from 20,031 sources before changing M2M. All 18 arrays were bitwise
  identical afterwards across three kernels and orders 0–5.
- Failing test: none in this stage.
- Blockers: native review pending.
- Files: cpp/gravity/{walk.*,multipole/,octree.*}, cpp/bindings/gravity_walk.hpp,
  pynbodyext/gravity/_hierarchy.py and tests/test_gravity_walk.py.
- Env: Windows OpenMP, CPython 3.11. Median of three order-five builds on
  100,000 uniform points fell from 1.30 s to 0.37 s on a shared host.
  Query times varied even for the unmodified monopole traversal. No speedup
  is inferred for that operation.

## 2026-12-30 — Codex, Cartesian fast multipoles

- State: in-progress
- Done: use existing P2M and M2M moments in a directional dual-tree walk.
  M2L accepts a pair by total degree, L2L translates to the children,
  L2P samples each leaf, and unresolved interactions use P2P. Siblings
  share unresolved source lists. Whole-set queries reverse the same
  cell pairs. External or blocked targets use separate receiver trees.
  Apply the split kernels to both the mesh and grid-free periodic variants.
- Next: connect physical measurements, then benchmark and check the package.
- Commands: TreePM and Tree-Ewald passed 336 regressions and all commit hooks.
  Standalone native tests passed. On two 4,096-particle samples the normalized
  net force in isolated whole-set evaluations stayed below 2e-16.
  In one clustered sample the order-five relative acceleration norm error
  fell from 5.98e-4 to 5.93e-6 as theta decreased from 0.65 to 0.30.
- Failing test: the first blocked mixed Plummer comparison assumed distinct
  source softenings excluded every M2L. A singleton target's floor can cover
  the full source range. At theta 0.7, 270 cells were accepted. Fully opened
  queries reached relative norm errors below 9e-16 on all three observables.
  Kept the original pair tolerance for forced opening. Also check the mixed
  path against a constant-length tree and the independent direct result.
- Blockers: native review pending.
- Files: cpp/gravity/fmm.*, cpp/bindings/gravity_walk.hpp, pynbodyext/gravity/,
  tests/test_gravity_fmm.py, tests/test_gravity_field.py.
- Env: Windows OpenMP. Force-scale indicators apply per isolated interaction.
  The screened kernels retain geometric and support checks.

## 2026-12-30 — Codex, physical callers and recipe replay

- State: in-progress
- Done: FMM passed 286 regressions and the commit hooks. Check isolated
  binding, unbinding, signed midplane speeds, torque groups, cylindrical
  fits and fixed particle fields through the shared solvers. The periodic
  torque control uses a converged Ewald sum even on a compact selection.
  Preserve default solver choices, the nearest-image chart and old coefficient
  archives. Updated calculator and radial-column versions, generated routes
  and grouped measurement keys. Existing pinned data remain historical.
- Next: profile the periodic modes and tune the large-particle paths.
- Commands: lint, type checks on all 16 source modules, 237 existing caller
  tests and 12 new end-to-end cases. A private local stellar selection also
  passed unit and repeated-query checks against the isolated particle sum.
  This selection tests numerical behaviour only.
- Failing test: taking a scalar norm via SimArray attempted to attach a
  unit to a NumPy scalar. Check both acceleration units explicitly and
  then compare the plain numerical norms. The targeted rerun passed.
- Blockers: native review pending.
- Files: gravity solver dispatch, kernels/gravity_options.py, potential
  analysis and product schema, radial measurements and query, torque,
  binding, tests/test_gravity_analysis.py.
- Env: Windows OpenMP. Simulation data and detailed measurements are kept
  out of the repository.

## 2026-12-30 — Codex, harmonic projection and repeated sampling

- State: in-progress
- Done: for a common spectral kernel, form one-dimensional phase powers
  and share products across consecutive lattice modes. Retain the grouped
  trigonometric path for mixed Plummer floors. Fixed 256-source reductions
  have the same summation order across thread counts.
- Next: verify a conservative acceleration budget and tune the walks.
- Commands: 288 cross-package tests passed with no docstring audit issues.
  After native mode integration, standalone C++, types, lint and 50
  periodic and analysis tests passed. In a unit-cube profile with 16,384
  sources and 2,847 conjugate pairs the phase calculations accounted for
  5.75 s of the original build and two 256-point queries. The new build
  took 0.134 s in the repeat profile vs 6.41 s in the first. Real-space
  sums still dominate repeated Ewald queries. These are single runs.
- Failing test: none in this increment.
- Blockers: native review pending.
- Files: cpp/gravity/reciprocal.*, cpp/bindings/gravity_modes.hpp,
  pynbodyext/gravity/_ewald.py, tests/test_gravity_modes.py.
- Env: Windows OpenMP. Sampled coefficient differences were below 1e-16
  in an independent native trigonometric check. Test mixed, repeated and
  extreme mode indices separately.

## 2026-12-30 — Codex, error budgets and cached tidal queries

- State: in-progress
- Done: add a conservative isolated force budget using Dehnen (2014)
  eq. 10 with disjoint source mass shares. Verify relative budgets after
  the first pass. An optimistic estimate at cancellation causes a second
  symmetric sweep. Keep the faster per-cell estimate selectable. Include
  the accepted truncation bound and sweep count in the result. Use a
  cached point walk for tree tides and reduce the minimum target count
  for parallel dual-tree queries against large fixed sources.
- Next: compare matched synthetic workloads and examine near-field costs.
- Commands: standalone native suite, 65 Python field and walk tests and
  gravity type checks passed. On a private isolated stellar selection
  the conservative bound reduced the upper error tail vs the local
  estimate, at the cost of more direct pairs.
- Failing test: a local threshold alone did not bound the total force
  error. Added a conservative policy and a cancellation case that needs
  the second pass. These bounds exclude floating-point errors.
- Blockers: native review pending.
- Files: cpp/gravity/fmm.cpp, walk.*, cpp/bindings/gravity_walk.hpp,
  _hierarchy.py, _solver.py, tests/test_gravity_fmm.py.
- Env: Windows OpenMP, one and three threads on the same prepared input.

## 2026-12-30 — Codex, short screening and continuum checks

- State: in-progress
- Done: use cell-ordered positions and sphere vs cell bounds before the
  neighbour loop. Keep original row IDs and handle image cells separately
  even at a half-box cutoff. Evaluate erfc and its first two derivatives
  from a common degree-ten local polynomial for resolved mesh complements.
  The direct lattice sum, compact core and very far tail stay analytic.
  Added uniform and Plummer sphere quadrature, zero-force probes and a
  mixed-resolution test with unequal particle masses.
- Next: run fresh-process scaling and compare precision at matched cost.
- Commands: 356 solver checks passed before tuning. Standalone native suite,
  48 walk and split tests and 22 continuum and split cases passed afterwards.
  A separate scan of two million radii found maxima below 5e-15 in the
  relative differences of all three radial factors vs analytic evaluation.
  With 65,536 uniform sources and 1,536 probes in a unit cube, the four-worker
  median near-field time fell from 0.736 to 0.137 s (three trials, split
  length 1.25/64 and cutoff 10.6 times that length). The difference in
  acceleration norm relative to the original was 1.2e-15.
- Failing test: an initial equal-mass shell sample had a large angular
  discretization error near some probes. The continuum check now refines
  both radial and polar quadrature and checks it separately from agreement
  with the discrete direct solution. The polynomial scan favoured degree
  ten over eight to keep the second derivative accurate in the far tail.
- Blockers: native review pending.
- Files: cpp/gravity/short_range.*, tests/test_gravity_split.py and
  tests/test_gravity_continuum.py.
- Env: Windows OpenMP, shared host, synthetic input. The extra position
  cache costs 24 bytes per source. Timings above exclude the FFT.

## 2026-12-30 — Codex, one guarded level of local refinement

- State: in-progress
- Done: add an optional MeshRefinement to P³M. The full root box is
  unchanged. Split local work by symmetric pair weights, use one padded
  fine filter difference and restore the finite zero mode. Budget memory
  across both levels and before building tides. Preserve a distinct
  near-origin pair whose separation is smaller than the spacing at L.
- Next: check high mass contrast in the reference sums and tune scheduling.
- Commands: standalone C++, lint, gravity static checks and 114 targeted
  tests passed. An independent prototype evaluated the two long filters
  separately, including the shell sums for matched targets. The merged
  filter uses one mesh. Mixed spline supports and a common Plummer length
  are both covered.
- Failing test: one probe sat exactly on the outer face, where its weight
  vanishes. Count the interior explicitly. Keep the original 32³ TSC unit
  check against an equivalent native-length calculation. A point missed
  the 0.3% Ewald goal at 0.3016%, so also verify convergence under
  interlaced PCS at the same resolution. Directly reducing -1e-18 to
  [0, 1) gave a spurious singularity. Retain zero in the interior of a
  shared chart and move fine sources by whole periods only.
- Blockers: native review pending.
- Files: _refinement.py, _solver.py, _split.py, _mesh.py, _hierarchy.py,
  snapshot and export boundaries, short_range.*, module.cpp and
  tests/test_gravity_refinement.py. Extended ADR-085 and both specifications.
- Env: Windows OpenMP. The patch is fixed and optional. It consumes extra
  memory and cannot recover missing matter outside the supplied sources.

## 2026-12-30 — Codex, reference summation under cancellation

- State: in-progress
- Done: opt into compensated summation on direct or direct Ewald fields.
  Use a residual per native observable and evaluate reciprocal modes at
  pair displacements before reducing weighted contributions. Preserve
  physical singularities and zero-mass tracers. Keep the cached structure
  factors for the standard path.
- Next: measure fixed-degree contractions and short-query scheduling,
  then verify the entire workflow on repeated unit-aware targets.
- Commands: standalone C++ and 40 precision, field, lattice and reciprocal
  tests passed. Checked all six permutations of three bodies and two box
  charts with exactly representable reflections.
- Failing test: adding a unit acceleration between opposite terms of
  magnitude 2^55 gave zero in standard double precision. In a second
  case with a mass ratio of 2^36, standard Ewald returned 12.72 or 99.57
  depending on source order. Compensated sums recover 1 and 99.568651
  respectively. Factored out option validation after the lint check.
- Blockers: native review pending.
- Files: gravity field and periodic accumulators, module.cpp, _solver.py,
  _ewald.py, tests/test_gravity_precision.py and both specifications.
- Env: Windows OpenMP. The reciprocal pair check scales as sources times
  targets times modes. It cannot restore lost input precision or ensure
  small relative error at exact cancellation.

## 2026-12-30 — Codex, shorter multipole translations and batch scheduling

- State: in-progress
- Done: specialize the Cartesian dot products at each supported degree
  while preserving row summation order. Reuse the direct solver's minimum
  work and worker limits for small batches of screened and dual-tree walks.
- Next: verify prepared snapshot queries and rejection of invalid columns.
- Commands: standalone C++ passed. Compared 39 arrays from the previous
  binary and this one on 16,384 sources. Potential, acceleration and tides
  were bitwise equal for isolated and screened multipoles and screened
  tree evaluations. An alternating, single-thread test of both versions
  in one process on 6,144 uniform sources gave median all-source times
  of 941 and 727 ms at order five, over seven measured trials. At order
  three the 256-point timings were essentially unchanged (43 ms each).
- Failing test: switching worker counts repeatedly exposed slow small
  batches. At 1,024 sources, 128 targets and four requested workers, the
  FMM median changed from 128 to 5.3 ms with the serial threshold. Whole
  process timings were noisy, so the paired comparison isolates translation
  costs and the results must be rechecked per machine and workload.
- Blockers: native review pending.
- Files: gravity/multipole/local.cpp, fmm.cpp, walk.cpp and short_range.cpp.
- Env: Windows OpenMP, shared host. The paired comparison uses the same
  tree and angle 0.55, including the tidal evaluation.

## 2026-12-30 — Codex, prepared physical fields

- State: in-progress
- Done: add prepare_gravity for repeated snapshot queries. Share input
  and output unit scaling with the one-shot functions, which still borrow
  the original arrays. Fix coordinates, masses, lengths and conversion
  context in the prepared result without retaining the parent snapshot.
- Next: benchmark the checked build and complete the two language guides.
- Commands: lint and gravity type checks, 120 unit, ownership, refinement
  and fixed-field tests passed. Changed mass, positions, units and the
  snapshot epoch after field construction. Tested source release, matched
  rows and concurrent probes including the first tidal request.
- Failing test: reproduced a masked source mass becoming its hidden number,
  an imaginary coordinate being cast away, and a masked target softening
  silently changing the physical force. Check these columns before casting.
- Blockers: public and native review pending.
- Files: gravity/base.py, _solver.py, _mesh.py, _validation.py,
  pyn_gravity.py, exports, snapshot tests and both specifications.
- Env: Windows OpenMP, all ten numerical solvers. The orbit callback
  retains its own physical kpc and km/s convention.

## 2026-12-30 — Codex, shared direct pass and worker bounds

- State: in-progress
- Done: reuse the direct packed, strided and symmetric loops for joint
  fields, analytic tides and compensated sums. Evaluate the pair distance
  once. Keep separate scalar and vector loops for single quantities.
  Use symmetric self evaluation only for the same rows and lengths.
  Treat requested thread counts as ceilings and avoid redundant changes
  to the native runtime. Load numerical validation only when checking
  a method so benchmark help works without the array dependencies.
- Next: validate the benchmark commands and run the scaling study.
- Commands: standalone C++ and 255 matched-row, view, precision, joint
  and snapshot tests passed. Compared all three pair laws against the
  previous build for 32,768 sources and 129 probes and for 2,048 sources
  acting on themselves. Outputs were bitwise equal. Alternating both
  versions in one process with 13 measured trials per case favoured the
  compact joint sums for all six cases. In the final run median wall time
  ranged from 56 to 67 ms for probes and 46 to 52 ms for self evaluation.
- Failing test: a first implementation using the entire tidal accumulator
  for ordinary fields slowed down both softened point cases. Use a compact
  scalar and three-vector accumulator for these requests. Keep the full
  accumulator for tides and compensation. A compiler report on this CPU
  showed a vectorized assignment-index loop and no vectorization of the
  direct source loops. Do not enable reassociation of sums.
- Blockers: native review pending.
- Files: direct.*, field.*, module.cpp, gravity configuration and validation,
  tests/test_gravity_joint.py and both specifications.
- Env: Windows, one worker in the comparison, shared CPU. Absolute timings
  depend on system load. No architecture-specific intrinsics required.

## 2026-12-30 — Codex, reproducible accuracy and cost comparisons

- State: in-progress
- Done: add synthetic ASV and independent process benchmarks, reuse the
  platform peak-memory reader and separate the preparation, first call,
  cached queries, ordering and full source evaluation. Record error tails
  at fixed probes and matched source rows. Group cost fronts by physical
  problem, field and oracle and keep mesh-only density separate.
- Next: run the matched scaling study and verify unitful patch options.
- Commands: eight benchmark tests and a small numerical and plotting
  smoke run passed. 445 gravity and caller tests passed in the preceding
  commit. Standalone native checks passed both with and without OpenMP.
- Failing test: the first help smoke test imported NumPy without site
  packages. Moving lazy numerical validation to the option check fixed it.
- Blockers: native and public review pending.
- Files: benchmarks/bench_gravity_solvers.py, benchmarks/compare/_peak.py,
  gravity_solvers.py, gravity_frontier.py, viz_mesh_scaling.py and
  tests/test_gravity_benchmarks.py.
- Env: fixed seeds. Worker peak includes the interpreter and input data.
  The cost of building reference samples is outside solver timings.

## 2026-12-30 — Codex, unitful solver options

- State: in-progress
- Done: route scalar unit strings and units through the shared scalar
  converter at the snapshot epoch. Convert both the patch centre and
  width into the physical orbit frame. Apply literal formatting to
  new tests without changing their arguments.
- Next: run the whole solver group on the locked build. Verify the
  example, bilingual guides and cost measurements.
- Commands: 96 focused tests passed. Ruff passed on the new gravity
  tests and both adapter modules.
- Failing test: the orbit callback rejected a width supplied in pc
  and the snapshot solver treated a scalar unit string as raw data.
  Added a cross-check at a nontrivial scale factor and Hubble parameter
  and a comparison of snapshot and orbit fields on the same patch.
- Blockers: human review pending.
- Files: gravity/pyn_gravity.py, analysis/potential.py, adapter tests,
  new numerical tests and both specifications.
- Env: Windows, Python 3.11, single worker for the two comparisons.

## 2026-12-30 — Codex, benchmark discovery across revisions

- State: in-progress
- Done: defer the new method vocabulary until benchmark setup. Signal
  a skipped measurement when a historical revision has no prepared
  gravity interface. New revisions still exercise the current methods.
- Next: time representative synthetic fields and publish matched commands.
- Commands: nine benchmark tests and the configured ASV check passed.
  The locked build loaded the extension from this worktree and reproduced
  the regular point potential in a periodic cube.
- Failing test: loading the latest benchmark file against the baseline
  could not import the new options module. Reproduced in ASV's historical
  environment. A simulated old module now tests setup without that import.
- Blockers: human review pending.
- Files: benchmarks/bench_gravity_solvers.py and tests/test_gravity_benchmarks.py.
- Env: configured ASV environment on the starting revision and local
  Python 3.11 with the locked dependencies.

## 2026-12-30 — Codex, derivatives of a fixed cubic potential

- State: in-progress
- Done: add an optional gradient of the sampled scalar potential for
  PM and split meshes. Retain one grid channel per shift. Differentiate
  only target weights. Correct potential, self force and all six tidal
  components. Keep the default odd mesh force and its antisymmetry.
- Next: check performance when many sources occupy translated periodic
  charts. Verify the complete installation and the example.
- Commands: 456 solver and caller tests passed after rebuilding the
  previous increment. Standalone native checks passed. The staged
  extension passed 51 derivative, mesh and split tests then 91 derivative,
  hierarchy, patch, snapshot and analysis tests including the orbit check.
  For 32,768 probes on a 64³ grid the native values and nine derivatives
  agreed with an independent tensor product within 2.2e-14. A single-thread
  median over five calls was 23 ms for the native implementation and
  917 ms for the NumPy calculation.
- Failing test: the original stencil could only gather precomputed
  fields. At 737 fixed probes the interlaced PCS spectral force had a
  p99 difference of 1.36e-4 from the numerical potential gradient.
  Differentiating the potential reduced this to 8.93e-10 while increasing
  the relative force error against Ewald from 1.75e-5 to 1.29e-4.
- Blockers: native review pending. The derivative mode requires PCS
  and excludes weighted refinement. Converge force and energy separately.
- Files: gravity mesh binding and kernel, _mesh.py, _split.py, physical
  field docstring, derivative tests, ADR-085 and both specifications.
- Env: Windows, Python 3.11, MSVC C++17. Synthetic complementary force
  and energy tests. Timings are indicative on a shared machine.

## 2026-12-30 — Codex, error–cost reports

- State: in-progress
- Done: mark the fastest measurement meeting the chosen ceiling in
  each matched group. Separate explicitly matched reference rows from
  external probes in report labels. Format small workloads in milliseconds.
- Next: complete native locality measurements and the scale runs.
- Commands: 468 solver tests passed in the previous increment. Twelve
  benchmark tests passed. Rendered warm, cold and all-particle plots
  for 39 configurations of the same 10,000-source sample.
- Failing test: the first charts showed negative values below a zero
  residual and tightly packed ticks on narrow ranges. Explicit nonnegative
  limits and a linear scale on narrow ranges fixed the previews.
- Blockers: human review pending.
- Files: benchmarks/compare/gravity_frontier.py, tests/test_gravity_benchmarks.py.
- Env: Windows, Python 3.11, software rendering and synthetic data.

## 2026-12-30 — Codex, periodic cell locality

- State: in-progress
- Done: index one shared fundamental cube for translated source clouds
  when possible. Retain the original pair subtraction on that chart and
  fall back to individual reduction for sources spanning several periods.
  Check external probes in other images and the half-period cutoff.
- Next: repeat fixed-source and patch benchmarks with the locked build.
- Commands: 61 focused tests passed with the trial extension. MSVC
  standalone checks with and without OpenMP covered the shared kernels.
- Failing test: the reduction path charged every pair for minimum-image
  correction in translated clusters. In eight alternating single-thread
  trials, a translated dense cloud took 184 ms of CPU time per short
  query before and 121 ms after. Six comparison cases differed by at most
  3.7e-15 in relative L2. Retain the raw subtraction for sub-ulp pairs.
- Blockers: human native review pending.
- Files: cpp/gravity/short_range.*, tests/test_gravity_split.py.
- Env: Windows, Python 3.11 and MSVC. Isolated kernel timings on synthetic
  inputs exclude mesh work and do not predict end-to-end speedup.

## 2026-12-30 — Codex, examples and conventions

- State: in-progress
- Done: paired method and unit guides, background and self conventions,
  coverage and memory limits, defaults in callers and an executable
  synthetic example. Document the benchmark and independent gradient tests.
- Next: finish scale and repeated timing studies, then repository checks.
- Commands: the example with two workers tested both boundaries, repeated
  rows and physical unit conversion. Package guide tests passed after
  repairing one link.
- Failing test: the first Chinese ownership link assumed a translation
  of ADR-038. Both guides now point to the published decision.
- Blockers: human review pending.
- Files: paired guides and maps, benchmarks/gravity*, examples/gravity_solvers.py.
- Env: Windows, Python 3.11, synthetic inputs only.

## 2026-12-30 — Codex, numerical alternatives

- State: in-progress
- Done: self-contained studies of tabulated regular periodic corrections,
  two single-cell bases and fixed queries in six worker orderings. The
  compiled kernels and the public method list remain unchanged.
- Next: report matched timings, memory, error tails and coverage.
- Commands: the locked build installed in this worktree. 489 focused tests
  passed including package guides and the native boundary. Both introductory
  guides and examples ran. Both mypy checks, lint, distribution and lock
  checks and the base-aware retention check passed. The study driver
  reproduced 12 table and 32 basis cases. Benchmark tests include exact
  polynomial gradients and a direct comparison of the two bases.
- Failing test: a coarse table left a face-normal force at a symmetry plane.
  Even with 32 intervals per half-axis and cubic stencils the p99 residual
  for a differentiated potential was 4.73e-4. The two independent isolated
  bases agreed to roundoff at production orders. High-order storage benefits
  and the slow convergence of close cells are documented separately.
- Blockers: human native review pending.
- Files: benchmarks/compare/gravity_studies.py and the basis and table
  experiments, paired benchmark guide and ADR-085, benchmark tests.
- Env: Windows, Python 3.11, NumPy 2.3.5 and SciPy 1.16.3. Synthetic data.
  Separate private isolated validation passed the physical unit and
  bounded-force checks. No simulation material in the repository.

## 2026-12-30 — Codex, translation and receiver geometry

- State: in-progress
- Done: moved the proposed decision to ADR-088 after an independently
  published proposal used its original number. The feature ID is unchanged.
  Separate a periodic translation at fixed receivers from regrouping
  targets in the dual walk. Test singleton reuse under reordering.
- Next: time the receiver hierarchy on sparse external probes, then
  finish the integration checks.
- Commands: 38 FMM and package guide tests passed. The base-aware document
  check passed. The test for an archived work item also passed unchanged
  on rerun outside the Windows sandbox.
- Failing test: the first component check changed batch size at the same
  time as translating a subset. Keeping target geometry fixed recovered
  the translated forces within roundoff. Compare changed geometries against
  Ewald and check tide convergence separately. A local Git clone test in
  the fast suite hit a sandbox MSYS permission failure. Preserve its log
  and repeat the suite in a regular worktree process.
- Blockers: human review of ADR-088 pending.
- Files: paired decision, solver guide, maintenance and work item, FMM tests.
- Env: Windows, Python 3.11, synthetic regression data. A separate local
  component experiment verified shard counts before selecting sources.

## 2026-12-30 — Codex, separate FMM receivers

- State: in-progress
- Done: added an optional external receiver capacity to the existing
  hierarchy. Unblocked self queries retain the same source tree in both
  directions. Singleton M2L retains all source orders and only the local
  rows needed at the centre. Added a receiver sweep to the benchmark driver.
- Next: break the refinement import cycle and complete the contract of
  the physical particle callback, then repeat integration checks.
- Commands: the C++17 standalone checks passed with and without OpenMP.
  The staged native library passed 487 gravity tests. An alternating
  same-process comparison returned elementwise identical values with
  full and reduced singleton rows. The synthetic sparse periodic pilot
  reduced 24.7 million direct pairs to 3.25 million. Dense queries saw
  little benefit or regressions. Retain the original default.
- Failing tests: the initial cache assertion configured a non-default
  order and expected a cached tree. Set the source default explicitly.
  First fast suite had three failures in 9,846 tests. The sandboxed
  local Git clone failed as noted above. Two independent package failures
  involve the missing related API entry and the new deferred cycle.
  The inventory check also ran during edits and needs regeneration.
- Blockers: human review of ADR-088 pending.
- Files: FMM, Cartesian translations, native adapter, prepared hierarchy,
  receiver tests, benchmark driver and paired solver guides.
- Env: Windows, MSVC 14.44, Python 3.11. Only synthetic timings recorded.

## 2026-12-30 — Codex, package boundaries

- State: in-progress
- Done: the refinement now receives plain target records, a weighted
  source subset from the particle owner and shared radial functions.
  Moved the background, screened transform, taper and pair adapter below
  the solver dispatcher. Added the related reference, field fit and orbit
  routines to the documentation of particle_field.
- Next: integrate the updated main branch and verify orbit callers.
- Commands: an official locked editable core rebuild completed. Ruff
  and mypy passed. Regenerated the catalogue. All 165 focused package,
  receiver, patch, orbit derivative and benchmark tests passed.
- Failing tests: reproduced the deferred cycle and missing related API
  section before the changes. Both original checks now pass without
  additions to the package dependency allowances.
- Blockers: human scientific and native review pending.
- Files: gravity data contract, screening, dispatcher, adapters, physical
  field documentation, analysis catalogue, paired decision and owner map.
- Env: Windows, Python 3.11, native extension loaded from this worktree.

## 2026-12-30 — Codex, orbit library integration

- State: in-progress
- Done: integrated main at f35bdbae. Kept both orbit_starts and
  particle_field in the public routes, regenerated the work index,
  disclosure payload and both inventory summaries after integration.
- Next: check a prepared field against the integrated orbit library.
  Profile the legacy joint tree query and repeat the repository gates.
- Commands: docs index and refresh_disclosure, base and retention check,
  then 117 package, gravity, orbit and property domain tests passed.
- Failing tests: none in this integration group.
- Blockers: human native review pending.
- Files: shared routes and generated documentation, upstream orbit library.
- Env: Windows, Python 3.11, editable native build.

## 2026-12-30 — Codex, joint isolated tree queries

- State: in-progress
- Done: moved the joint direct accumulator to the shared native field
  interface. A prepared isolated tree now computes potential and force
  in one walk. Single observables use the same compile-time selection.
  Reuse leaf ordering for large self queries and the existing target
  scheduling limit for sparse, expensive queries. Preserve input row
  order. Keep the tidal walk separate.
- Next: check tracer initial conditions with orbit superposition.
- Commands: OpenMP and serial C++17 suites passed. 288 Python tests
  passed across direct, tree, targets, particle layouts and snapshot
  adapters. Timed an alternating native pilot with identical outputs.
  On 32,768 uniform particles, four workers and order five, median
  full times were 1.41 s for two walks, 0.883 s for one in input order
  and 0.747 s for a joint walk in leaf groups. On 128 targets among
  131,072 sources, the same three timings were 32.6, 18.7 and 5.39 ms
  with the last case distributing the external queries over workers.
- Failing tests: none in this group. Earlier performance measurements
  of the two-walk joint interface require replacement.
- Blockers: human native review pending.
- Files: shared pair accumulator and traversal, native adapter, hierarchy,
  joint tests, ASV, solver guides and decision.
- Env: Windows, MSVC 14.44, Python 3.11. Synthetic pilot, shared CPU.

## 2026-12-30 — Codex, fixed P³M source lists

- State: in-progress
- Done: store source columns in cell order and validate the split and
  lengths once. Keep raw coordinates for multi-period charts, preserve
  row identity and schedule complete self queries in cell order.
  External target reordering does not change a target's pair sequence.
- Next: check the new orbit library and repeat the final benchmark matrix.
- Commands: 475 tests in test_gravity*.py passed. Standalone C++17 passed
  with and without OpenMP. On 262,144 synthetic sources a four-run pilot
  found median full short times of 2.70 s originally and 1.81 s using both
  cell-ordered targets and packed mass and softening. A separate uniform
  million-source, one-worker test used a 0.05 cutoff, alpha 100 and
  length 0.002 in unit boxes. Median short-only latency with an explicit
  length vector fell from 3.95 ms to 44.9 µs at one target and from
  20.1 to 7.44 ms at 128 targets. Single list builds rose from 80 to
  157 ms. Equal broadcast lengths already avoided the full length scan.
- Failing tests: none. The private cell binding changed with its callers.
- Blockers: native design review pending.
- Files: short_range, gravity binding, screening, split, patch and tests.
- Env: Windows, MSVC 14.44, Python 3.11, shared CPU. No PM or FFT times
  in these isolated kernel measurements.

## 2026-12-30 — Codex, launch identity in orbit libraries

- State: in-progress
- Done: the orbit library treats the new fixed particle callback and
  direct_field as prepared physical models. Hash their source columns
  once on first use. Include G, effective solver settings and the caller's
  optional label. Keep ordinary callbacks and existing models unchanged.
  Document replay with a fixed FMM receiver geometry.
- Next: report realized real-space cutoffs and refresh performance records.
- Commands: installed the locked core from the independent tree with
  uv sync --locked --all-packages --all-extras --reinstall-package pynbodyext-core.
  Verified the cubic regular part. Ran the gravity analysis, orbit launch,
  science, library, comparison, fitting and property boundary tests (79 passed).
- Failing tests: before the change, two point masses on opposite sides
  of a launch produced identical potentials, opposite forces and the same
  anonymous field identity. Both launches were accepted. The second now
  fails even when the same manual label is supplied. Initial unit fixture
  assumed that 200 pc converts to exactly the floating-point literal 0.2
  in kpc. It differs by one ulp locally. Test against the actual conversion
  and pin sensitivity to a single-bit change.
- Blockers: human review pending. Rebuild earlier anonymous particle starts.
- Files: potential callbacks, Schwarzschild launches, gravity analysis
  tests, paired orbit guides and disclosure.
- Env: Windows, locked Python 3.11.15 with MSVC 14.44.

## 2026-12-30 — Codex, realized Ewald support

- State: in-progress
- Done: report the maximum real-space cutoff used across target blocks
  and keep the prepared source cutoff unchanged.
- Next: check ordered target scheduling in the screened tree walk.
- Commands: Ewald, mode lattice, precision, tree-walk and FMM tests (71 passed).
- Failing tests: a 1.17-box spline floor in the first target block
  previously reported 0.696 box in all three periodic sum methods.
  Accelerations already agreed with a longer sum to 2.5e-14 in this check.
  Added tests of the report, all fields and the following smaller query.
- Blockers: human review pending.
- Files: gravity/_ewald.py and test_gravity_ewald.py.
- Env: Windows, locked native core.

## 2026-12-30 — Codex, shared scheduling and receiver checks

- State: in-progress
- Done: share one leaf scheduling loop across isolated and screened
  point walks. Reject out-of-support subtrees using squared distance
  before taking a square root. Check the complete target metadata
  against immutable tree data before symmetric or grouped self queries.
- Next: install the final native core, repeat the public and private
  reference comparisons and run the repository gates.
- Commands: OpenMP and serial standalone C++ suites passed. 210 Python
  tests passed, including permuted, complete and blocked calls with
  tensor requests. A four-worker pilot rotated four traversal variants
  on identical synthetic data and checked exact output. Median wall
  time for the short walk on 131,072 uniform sources was 3.81 s in
  input order, 2.32 s with leaf scheduling, and 2.15 s with squared
  rejection too. For 8,192 clustered particles the same measurements
  were 0.450, 0.463 and 0.437 s. Additional image culling gave no clear
  benefit. Retain the same particle test and opening rules.
- Failing tests: passing reversed matching rows together with a false
  assertion of self order to the private dual walk produced two spurious
  singularities in a three-source test. It now raises. External rows
  still work. The Python solver never asserted self for such a query.
- Blockers: native design review pending.
- Files: native tree scheduling, walk validation and tests. The direct
  nearest-image path explicitly retains its displacement reduction.
- Env: Windows, MSVC 14.44, synthetic tests on a shared CPU.

## 2026-12-30 — Codex, machine precision at opposite faces

- State: in-progress
- Done: recover the low part of coordinate differences at image
  boundaries. Use signed Fourier representatives. Preserve exact
  input positions for refined short pairs. A left probe that would
  round onto a positive source remains signed. Cover its possibly
  larger negative image range in the mesh-free walks.
- Next: rebuild the locked extension and run broad verification.
- Commands: 293 reference, screening and periodic tests plus 255
  isolated, unit, analysis, mesh, import, fixture and other integration
  cases passed. Serial and OpenMP C++17 suites passed. Compared moving
  roundoff recovery to each translated target in a local timing pilot.
  It showed no consistent speedup. Keep the common displacement rule.
- Failing tests: at unit period, opposite coordinates of 2e-17 and 1
  previously looked coincident to direct and linked pairs. At the
  representable value just below one, the force could be high by 39%.
  Also found an artificial singularity after mapping a ten-period
  probe onto a 0.1-period local grid. Reproductions now agree with
  the analytic singular part. Checked the first derivative of weak
  softened forces, nearest-image half-box ties and the second negative
  image within an extended spline. Interpolated forces can still have
  appreciable relative errors near a zero.
- Blockers: native review pending.
- Files: native displacements, periodic coordinates, screening,
  refinement, reference tests and paired guides.
- Env: Windows, MSVC 14.44, Python 3.11, synthetic double precision.

## 2026-12-30 — Codex, torque origin and image ties

- State: in-progress
- Done: keep periodic positions and mesh phase independent of the torque
  origin. Compute accurate levers with the same minimum-image subtraction
  as compensated phases. A compact tree with a box uses a selected row as
  its anchor. Direct diagnostics report the image boundary even for a
  compact sample. Advance both torque signatures to 2. Check exact ties
  separately from values rounded to half a box in native nearest images.
- Next: rebuild the locked package and repeat the repository gates against
  one fixed revision. The previous fast process had imported modules before
  the shared periodic-offset routine was introduced.
- Commands: both serial and OpenMP C++ tests passed. A temporary optimized
  extension passed 686 gravity, analysis, package, kernel and guide cases.
  Checked 40,960 array displacements and 21,840 native queries against
  exact rational reductions, including opposite faces, ties and many turns.
  Disclosure and documentation checks passed. A fresh process verified
  the preceding locked build on both local data checks and the examples.
- Failing tests: moving only the torque origin shifted a 36-cells-per-axis
  mesh, changing PM accelerations by 2.22% in L2 on 72 synthetic rows. It
  could also merge distinct coordinates. A displacement just below half
  a period chose the opposite force direction when it rounded onto a tie.
  Added regressions for both signs, swapped pairs, torque and conservation.
  Exact ties retain the established conventions. The in-flight broad run
  reported failures in Ewald callers. Investigate its full log and rerun.
- Blockers: native design review pending.
- Files: field displacements, neighbourhood, Ewald, torque, tests and guides.
- Env: Windows, MSVC 14.44 and Python 3.11.

## 2026-12-30 — Codex, executable Python help

- State: in-progress
- Done: describe field preparation, solver options, nearest images and
  periodic references in Python help. Give each method a complete input
  and a numerical assertion. Exercise the package examples in a normal
  extension-enabled test.
- Next: freeze synthetic workloads for the benchmark report.
- Commands: 136 doctest statements across five modules passed. Another
  140 package, interface, unit and field tests passed. Regenerated the
  English analysis catalogue.
- Failing tests: 14 expressions in four legacy method examples depended on
  a source object created in a separate docstring. The catalogue also
  flagged a two-sentence summary. Both checks now pass without exclusions.
- Blockers: native design review pending.
- Files: gravity Python help and field tests.
- Env: Python 3.11, native Windows build.

## 2026-12-30 — Codex, integrate adaptive field validation

- State: in-progress
- Done: integrate main at 0622c5f7. Keep compact cylindrical templates,
  quality metadata and the independent field audit. Route cylindrical
  sampling through the common gravity interface. Preserve old implicit
  sampler keys and model layouts at order 3. Record explicit methods,
  zero openings and nondefault orders. Regenerate shared indexes.
- Next: assess the joint sampler for the new adaptive reference. Rerun
  broad checks on a stable build and the synthetic cost sweeps.
- Commands: locked sync with a fresh native install, 311 scoped tests,
  Ruff, documentation, disclosure and ASV checks (both environments) pass.
- Failing tests: 72 imports in a broad run straddled an edit to the shared
  displacement module. A clean run is pending. The initial merge gave
  307 passes and a legacy signature failure. Kept the existing pin and
  added three replay regressions. The first ASV dependency fetch timed
  out. The isolated build and discovery passed on retry.
- Blockers: native design review pending.
- Files: cylindrical kernel, potential analysis and recipe, guides, tests,
  generated indexes and ADR-088.
- Env: Python 3.11, MSVC 14.44, Windows.

## 2026-12-30 — Codex, sample the adaptive particle reference once

- State: in-progress
- Done: share each partition's source and one joint solve for the
  candidate field and validation probes. Keep independent shell sums,
  calibration and validation membership separate.
- Next: publish the scaling configurations. Run all gates on a fixed tree.
- Commands: Ruff and 95 scoped tests passed. With 50,000 synthetic sources,
  variable spline lengths, 1,024 probes and four threads, medians from
  eight alternating repeats changed from 183 to 103 ms for direct sums
  and from 140 to 84 ms at order 5 with opening 0.4. Both observables
  matched separate calls exactly. These are local timings.
- Failing tests: none in the scoped checks.
- Blockers: native design review pending.
- Files: analysis/_potential_sources.py and test_gravity_analysis.py.
- Env: Python 3.11, MSVC 14.44, Windows.

## 2026-12-30 — Codex, repeatable benchmark settings

- State: in-progress
- Done: freeze 21 synthetic workloads, the five matched frontier inputs
  and their physical sample requirements. Record command lines and phases
  in both benchmark guides.
- Next: measure the fixed build from small systems to a million particles.
- Commands: Ruff and 17 benchmark tests passed.
- Failing tests: none in the scoped checks.
- Blockers: native design review pending.
- Files: benchmark guides, gravity_sweeps.json and benchmark tests.
- Env: Python 3.11, Windows.

## 2026-12-30 — Codex, share numerical dependencies and pin the import boundary

- State: in-progress
- Done: select new bindings through the dependency probe. Separate missing
  builds, failed loads, missing symbols and execution errors. Verify that
  existing kernels still work with an incomplete extension. Centralize the
  wavevectors and Nyquist convention in grids and share bounded row slices.
  Make the grid example executable in isolation.
- Next: cross-platform installed builds and non-data tests, final matched
  measurements, full suites and interpretation of error tails.
- Commands: the pre-refactor make check equivalents passed with 10,075
  fast tests, 11 skips and 76 deselections. The import check against
  0622c5f7, Ruff, typing, docs, disclosure and 733 targeted tests passed
  on the revised dependencies. Both numerical helpers and dependencies
  passed 27 doctest statements. A further 123 tests passed after the
  example update. A supplemental 36-case stress test of
  fully opened walks against their respective particle solvers gave a
  maximum scaled difference of 1.69e-14, including tides. For 96 isolated
  tests on unequal-mass clumps, the maximum acceleration error consumed
  13.1 percent of the per-point bounded budget. These samples do not
  provide a worst-case empirical guarantee.
- Failing tests: the CI import check, separate from the local make target,
  found eight new private edges. A standalone run found two sample_grid
  expressions missing a fixture. Fixed both without changing test
  exclusions or the guard's list of shared modules. Rechecked formatting
  after correcting a quote style in the grid input checks.
- Blockers: native design review pending.
- Files: gravity backends, shared grids and dependency probes, numerical
  tests, guides, indexes and ADR-088.
- Env: Python 3.11, MSVC 14.44, Windows.

## 2026-12-30 — Codex, accuracy and cost on matched synthetic samples

- State: in-progress
- Done: measured the Windows solver at c34b7cff on 21 workloads (205 rows)
  through one million sources. Recorded query, preparation and full costs,
  peaks, errors, cancellations, layout, mesh resolution and worker scaling
  in both benchmark guides. Kept the 52-row Pareto comparison separate from
  16 new seeds at nine fixed settings. The single 48-cubed PCS P³M grid
  met the relative force p99 ceiling 0.001 on 13 of 16 external batches and
  12 of 16 samples from complete evaluations. The two interlaced grids met
  it in every trial. Do not generalize those frequencies to a new sample.
- Next: correct compiler-dependent accumulation and investigate the
  pre-existing stalled orbit example, then integrate the latest main.
- Commands: the named sweeps, all three phases of gravity_frontier, all
  four gravity_studies experiments, 18 benchmark tests, Ruff. Replaying the
  original seed reproduced all nine configurations and error statistics.
- Failing tests: PowerShell rounded a long decimal passed as a numeric
  argument for t-span. Repeated those five rows with the exact arguments
  read from JSON and regenerated the three fronts. Native P2 at c34b7cff
  passed installation on three platforms and 10,094 tests on Windows.
  Linux had 27 joint-field equality failures. Both Linux and macOS also
  failed the rotating tracer fit, reproduced on main at 1c8e0476 in run
  52702292709. The synthetic GCC reproducer failed with one and three
  workers. A two-file contraction control passed.
- Blockers: cross-platform regressions above and native review.
- Files: gravity_studies.py, test_gravity_benchmarks.py, benchmark guides,
  paired acceptance criteria. Raw data are local only.
- Env: Windows, Core i7-1360P, MSVC 14.44, Python 3.11.15, GCC 14.1 control.

## 2026-12-30 — Codex, direct and tree accumulation on FMA-capable builds

- State: in-progress
- Done: integrated main through #185, including the two benchmark indexes.
  Kept explicit fused displacements. Disabled implicit contraction only in
  the direct and Barnes–Hut translation units on GCC and Clang. Added native
  checks of joint and separate sums for both kernels and odd probe counts.
- Next: verify the coupled orbit fit, rerun compatibility and full checks.
- Commands: locked all-package native rebuild, private-import check against
  origin/main, C++17 serial and OpenMP suites with MSVC 14.44 and GCC 14.1,
  840 Python gravity, native, grid, orbit and analysis checks passed.
  Repeated isolated sample and single-component periodic comparisons locally.
- Failing tests: with x86-64-v3 and aggressive contraction the original
  synthetic probe had 20 exact comparisons fail with one worker and 16
  with three. Both complete suites passed after the change. No equality
  test or tolerance was relaxed. Hosted runners still need confirmation.
- Blockers: native and scientific review pending.
- Files: cpp/gravity/rounding.hpp, direct.cpp, traversal.cpp, test_core.cpp,
  paired native guides and regenerated catalog.
- Env: Windows, Python 3.11.15, MSVC 14.44, GCC 14.1.

## 2026-12-30 — Codex, rotating tracer integration across reduction orders

- State: in-progress
- Done: restored the default 1e-9 optimizer tolerance in the analytic
  example. Verified the stored first-order gap against the fitted objective.
  No solver, physical scales, aperture, regularization or held-out checks
  changed. The printed nine measurements and Jacobi drift were unchanged.
- Next: verify both repairs on hosted platforms, then update review evidence.
- Commands: example in a new output directory, 38 fit and science tests,
  Ruff. On 24 permutations of the constraint rows for each fit, all 72
  trials met the simplex test before correction, within 2,406 iterations.
- Failing tests: the 1e-7 override left a large gap for two of the first
  five moment orderings locally. Also reproduced on all three platforms
  at main 1c8e0476. One existing dict constructor lint was corrected in
  the exercised test file.
- Blockers: hosted checks and human review pending.
- Files: schwarzschild_rotating.py, test_schwarzschild_science.py,
  both Schwarzschild performance guides and regenerated catalog.
- Env: Windows, Python 3.11, native build with OpenMP.

## 2026-12-30 — Codex, cross-platform confirmation and distant coordinates

- State: in-progress
- Done: hosted run 52706857208 at 1eaf9fe3 passed all nine jobs.
  Non-data suites passed on Linux (10,197), macOS (10,204) and Windows
  (10,205). Linux with snapshots and pandas passed 10,277 with eight
  optional adapter skips. Both distributions and the three core-only
  installations passed. PostgreSQL passed 43. The previous equality and
  tracer failures are resolved. Both ASV discovery paths passed.
  Preserve grid phases when either endpoint is many periods away. Use the
  existing reduced cell index for distant clouds and recover the offset
  before selecting cells for a remote probe. Directly check the tidal
  trace using a sum of compact densities including noncentral copies.
- Next: bound grid sampling scratch and retain FMM receiver geometry.
- Commands: seven new precision cases reproduced on the previous build.
  The candidate passed 36 grid phase cases and 630 cell configurations
  (24,570 probes) against the independent real sum. The standard and
  fully opened hierarchical Ewald traces passed the Poisson identity.
- Failing tests: at x = 2^51 + 0.5, probe 0.34375, L = 1, the original cell
  test omitted an in-range pair. The reverse chart problem could also
  affect distant probes. Subtracting an unreduced grid origin could put
  distinct particles on the same node. Regressions retain these inputs.
- Blockers: final suites and native scientific review.
- Files: short_range.cpp, _mesh.py, three gravity test modules, ADR-088,
  solver guides, both specifications and catalog.
- Env: MSVC 14.44, Python 3.11, Windows, hosted Linux, Windows and macOS.

## 2026-12-30 — Codex, bounded grid sampling

- State: in-progress
- Done: share grid batches across all gathers. Reuse coordinates and
  matched rows across the two grid phases and tensor channels. Keep the
  receiver tree intact. Fixed the scratch growth for full or mixed queries.
  The preceding precision increment passed 253 focused cases after rebuild.
- Next: exercise both particle references and the PM wave in the example.
- Commands: the million-source interlaced PCS 64 comparison in the
  benchmark guide. Peak MiB through the self pass fell from 343 to 221
  and from 443 to 317 with tides. Hashes of all three complete arrays
  matched. Repacking those accelerations at row strides 32 and 24 bytes
  reproduced the respective net force fractions 1.60e-17 and 3.96e-17.
- Failing tests: both gather-cap tests exceeded the cap before the fix.
  Retain the full and partial matches and both grid gradient policies.
- Blockers: final suites and native scientific review.
- Files: _mesh.py, test_gravity_mesh.py, solver and benchmark guides.
- Env: Windows, MSVC, Python 3.11, four workers for the measurements.

## 2026-12-30 — Codex, executable reference comparisons

- State: in-progress
- Done: the synthetic example now compares all seven approximate particle
  methods with boundary-matched references and exercises pure PM on a
  density wave. The batch error and explicit physical units share the
  original fixed-field example. The mesh batch increment passed 273 tests.
- Next: rerun cross-platform and data suites and open the review.
- Commands: examples/gravity_solvers.py --threads 2, also one worker.
  The largest norm ratio was 1.16e-4 and the largest absolute error in
  the x component of the wave force was below 2e-16. The analysis module
  passed 41 tests, including a regression that exercises the whole script.
- Failing tests: none at this step.
- Blockers: final suites and native scientific review.
- Files: examples/gravity_solvers.py, paired example guides,
  tests/test_gravity_analysis.py.
- Env: Python 3.11 with the rebuilt native extension.

## 2026-12-30 — Codex, review and verification of PR #186

- State: review
- Done: implemented the isolated, nearest-image and periodic contracts,
  the references, field solvers, analysis adapters, numerical studies and
  paired guides. PR #186 targets main. The solver and example revision
  is 27fb7f98. All five jobs in run 52712187483 and all nine jobs in
  run 52712095672 passed. P2 non-data passed 10,210 on Linux, 10,217 on
  macOS and 10,218 on Windows. The full Linux suite with snapshots and
  pandas passed 10,290 with eight adapter skips. Both distribution formats,
  three core installations and 43 PostgreSQL tests passed. The PR records
  the hardware and optional-dependency coverage.
- Next: review ADR-088 and PR #186. Confirm the boundary and self terms,
  the derivative conventions, the isolated FMM bound, orbit field
  identity, version changes and the documented modelling limits.
- Commands: Windows equivalents of make check (10,211 passed,
  11 skipped and 76 deselected), make test-all
  (10,287 passed with 11 pandas skips) and the additional pandas
  3.1.2 full run (10,298 passed without skips).
  Both ASV discovery modes, both introductory guides and the private
  import check against origin/main passed. Replayed t-pm, t-meshlarge
  and t-large. Earlier error statistics matched for all 12 probe
  configurations and seven samples of particle results. With units scaled
  by powers of two, 25 solver and kernel cases preserved all three
  quantities and repeated queries. Regenerate docs-index and check
  retention after integration.
- Failing tests: none on 27fb7f98. Four full-suite warnings concerned
  empty data, a deprecated unit helper and inference of HDF units.
  See the earlier entries for the compiler contraction, example
  tolerance and distant-coordinate failures and their regressions.
- Blockers: independent native and scientific review. The automated
  reviewer skipped the change because of its size. Do not treat passing
  workflows as approval.
- Files: work item, paired specifications, acceptance history and index.
- Env: Windows Python 3.11 with MSVC and GCC standalone checks, hosted
  Linux 3.11, macOS 3.13 and Windows 3.14. The macOS job used the serial
  runtime. Simulation-specific measurements stay local.

## 2026-12-30 — Codex, shared force selections after #187

- State: review
- Done: Integrated main at 8cc2bca7 after all five PR jobs passed on
  14d21e0f. Extended the common selection used by both gravitational
  moments. Kept the fit kernel validator with the potential model.
  Full periodic sources can act on compact virial receivers, including
  an ID subset of a tracked torque measurement. Keep joint compactness
  for minimum images and retain the unwrapped gas and history rules.
  Forward the boundary, reference and solver diagnostics when present.
  Version 2 keys preserve the old relative parameter order and reject
  stale recipes. Archived torque arrays without solver details still work.
- Next: Recheck all platforms and snapshot suites on this integration.
  Review the signed force moment and the physical velocity convention
  independently from the force law.
- Commands: Located TensorVirial and ran the existing torque and virial
  subset (104 passed). Ran the new live and detached checks, then
  60 signature and gravity tests and a wider 55-file integration suite
  (1,076 passed). Ruff, mypy on 639 files and the private import check
  against origin/main passed. Regenerated the index and disclosure.
- Failing tests: None remaining in the focused suite. Eight new cases
  initially rejected compact receivers with noncompact periodic sources.
  Two upstream pins detected the new keyword-only controls. Test both
  the original unversioned keys and the new full signatures explicitly.
- Blockers: Independent scientific and native review.
- Files: Shared selection, virial reduction, torque and potential
  declarations, neighbourhood geometry, tests, paired guides, ADR-088
  and generated catalogues.
- Env: Windows, Python 3.11, existing MSVC build. The integration changes
  no native translation unit or dependency.

## 2026-12-30 — Codex, energy derivatives and integration evidence

- State: review
- Done: On 8d4c7f95 all [five PR jobs](https://github.com/wx-ys/pynbody-extras/actions/runs/52728598408)
  and [nine compatibility jobs](https://github.com/wx-ys/pynbody-extras/actions/runs/52728611651)
  passed. Linux full with snapshots and pandas passed 10,367 with
  eight WebGPU skips. The Windows 3.11 fast suite passed 10,288,
  full passed 10,364, and full with pandas 3.1.2 passed all 10,375.
  The first two skipped 11 optional pandas cases. Confirmed ASV
  discovery in the managed and benchmark environments. Added independent
  checks using finite differences of the total potential energy with
  fixed masses, softening and box. All 154 focused gravity, torque
  and virial tests passed including three new cases.
- Next: Check the final test-only numerical changes in the PR workflows.
  Review the symmetric and antisymmetric reductions together. The
  derivative check on the paired particle law does not assert that
  spectral mesh forces equal derivatives of a sampled potential.
- Commands: Ran Makefile equivalents in the managed environment for
  check, test-all, docs-index and disclosure. Repeated test-all with
  uv run --no-sync --with pandas==3.1.2 python -m pytest -q -rs.
  Ran both README examples and both ASV checks. Rechecked Ruff and the
  focused tests after adding the potential-energy comparison.
- Failing tests: None. The four standard full-suite warnings concern
  empty input, a deprecated unit helper and HDF unit inference.
- Blockers: Independent native and scientific review.
- Files: test_gravity_virial.py, paired tensor virial guides and work
  item. No solver or extension changes after 8d4c7f95.
- Env: Windows 3.11, hosted Ubuntu 3.11, macOS 3.13 and Windows 3.14.
  Hosted macOS lacked the optional OpenMP runtime.
