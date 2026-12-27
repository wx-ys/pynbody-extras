# FEAT-0087: Filament skeletons, profiles and transport

## Context

Issue #168 asks which filaments different tracers recover and how much
material crosses their sections. A binary mask, a density ridge and a
persistent connection have different definitions. A branch point alone
does not establish a density saddle.

## Goal

Extract spatial networks in two or three dimensions and use their measured
geometry for reproducible, oriented profiles and transport budgets.

## Expected behavior

Expose detached measurements and postprocessors on existing grid and image
values. Use physical distances, retain periodic paths and missing support,
and provide a route from selected particles through deposition. A user can
also supply measured vertices and links. Distances and tracer comparisons
operate on segments. Each snapshot has its own geometry and velocity frame.

## Non-goals

Inferring depth or physical flux from a velocity coordinate, inferring
boundary motion from a match, or equating a component merge tree with
a complete Morse complex. No automatic selection of a universal width.

## Acceptance criteria

- [x] Separate the station half-contrast width from the branch background
  radius. Allow a further correspondence cut on two peaks and a saddle.
- [x] Recover paths, loops, ends and junctions on regular grids and images.
  Distinguish geometric, multiscale ridge and persistence measurements.
  Check scales, masks, branch pruning, critical labels and periodic seams.
  Recover face-centred tubes without duplicate tracks, distinguish two
  resolved transverse peaks and expose local refinement status.
- [x] Measure physical length, curvature, transverse and longitudinal profiles,
  widths and line mass. Preserve arbitrary field units and finite support.
  Use the measured field's epoch for unit-bearing cuts and backgrounds on
  images and grids. Reject conflicting conversion factors.
- [x] Query closest segments and compare different tracers and epochs with
  explicit direction, offsets, coverage, ties and unmatched branches.
- [x] Integrate directed disk and lateral mass, momentum and angular momentum
  fluxes. State areas, overlap, moving frame, magnetic alignment and signs.
  Preserve station labels and the set of physical samples when reversing a
  curved branch, including closed paths and periodic crossings. Reject PPV
  and projected transport.
- [x] Exercise recipe sharing, selections, portable replay, analytic fields,
  convergence, local snapshots and the complete repository checks.
- [x] Provide paired guidance, an executable example, method comparisons,
  numerical evidence and limitations.

## Design notes

Use the existing postprocessor and Pipeline contracts for graph inputs.
The numerical kernels operate on measured arrays. Reuse the existing
grid geometry, interpolation, surface budgets and typed unit conversions.
Record the estimator choices in ADR-077.

## Test plan

Start with a thin cross, a winding periodic line, a subcell Gaussian tube,
two merging peaks, a circular arc and a uniform translating and rotating flow.
Compare with exact segment projections, annular integrals and independent
flux sums. Vary noise, sampling, grid scale, tracer and field coverage.

## Review criteria

- Sample strided channels from their spatial corners without expanding
  flat cell IDs again. Keep sampling adjoint to deposition across batches
  and periodic seams.
- Reuse the common timeline reader, preserve the angular origin on meshes
  and compare directed disks to moving triangles in a translating frame.
- Protect local geometry against loss of precision from a large origin or
  cumulative arc length. At the curvature limit, exclude the singular strip
  consistently from transport and branch-wide profile support. Cover
  closely spaced vertices far from the coordinate origin, retain
  resolved smaller apertures and expose the roundoff estimate. Check
  angular momentum under the image change on a winding loop.
- Resolve oblique tubes in both directions. Reject spurious tracks whose
  apparent negative normal curvature can be explained by leading
  discretization error. Retain resolved weak and saddle-like profiles.
- Recover circular curvature under unequal vertex spacing and changes
  in station spacing. Retain sign changes at inflections.
- Recover the faintest sliding interval even between much brighter
  structures. Preserve masks and physical units in live and detached data.
- Bind static cuts to their supplied conversion factors. Distinct epochs
  must survive recipe caching and replay, including conflict checks. Keep
  masks and unit owners aligned on grid, surface and filament samples.
- Deposit aligned species masses from the same particle selection as the
  gas. Confirm that atomic, ionized and molecular hydrogen sum to the
  hydrogen budget on fixed sections when they share one velocity field.
  Preserve named-field recipes and reject number densities used as masses.
- Compare candidate counts, graph topology and measured values before and
  after optimizing mixed segment lengths, large foregrounds and grid reads.
  Include periodic and empty cases.

## Verification

### Initial results

- The first import failed before registration. A face-centred tube then
  exposed an overshoot in the local fit. Further controls covered missing
  neighbours, exact coverage, corner ties, reverse traversal and the epoch
  of scalar cuts. All 116 feature tests passed on Python 3.11 through 3.14.
  The larger set on 3.11 passed 222 tests including adjacent contracts.
- The fast suite passed 8,386 tests, with 11 skipped and 71 deselected.
  The full suite passed 8,457 tests, with 11 skipped.
  Distribution, typing, catalogue and guide checks passed. Both installed
  distributions replayed the same nine-station recipe outside the source tree.
- Two lines of particles crossed at right angles in projection. Placing them
  at the same depth or 8 kpc apart produced identical PPV cubes. Both
  configurations had one branch per channel and a junction in the summed
  column density. The 3-D fields had one and two components respectively.
- A two-peak tube provided 288 comparisons across dimensions, resolutions,
  orientations, noise levels and estimators. With axial s and radial d in
  kpc, the signal was `exp[−0.65((s/5)²−1)² − 0.5(d/0.7)²]`. The interior
  was `|s| ≤ 4 kpc`. At 64³ with independent noise of standard deviation 0.08,
  median recovered length divided by the true interior length was 1.071 for
  thinning, 1.000 for multiscale ridges and 1.035 for persistence. A good
  axial distance alone cannot diagnose staircasing or extra branches.
- On a closed tube in an affine flow, 240 comparisons of mass, momentum,
  angular momentum and kinetic advection agreed with independent divergence
  integrals after accounting for polygon length. Four angular samples could
  reproduce mass while missing kinetic power by 2.7% in the same field.
- See the [measurement guide](../../filaments.md) for local zoom tests,
  resolution and orientation controls, deposition choices and limits. The
  original data and local validation outputs are excluded from the change.

### Review outcome for PR #173

- Reproduced off-axis tracks on an oblique tube, false support near the
  focal radius, a lost faint interval and different results after detaching
  masked arrays and calibrated cuts. Fixed these cases and checked both
  replay and direct measurements.
- On 24 isotropic 48³ tubes the greatest interior vertex distance to the
  true axis dropped from 1.663 kpc to under 0.00178 kpc. With a cell
  aspect ratio of two, one of 603 interior vertices was still more than
  1 kpc away. The estimator requires a resolution check.
- At an offset of 50,000 kpc, a fixed margin missed 351 of 1,024 singular
  side strips. Accounting for the local precision also worked after
  resampling. For 105 translated and rotated circles, all 121,920 vertices
  distinguished radii 4 and 3.9999 kpc. Checked the change in angular
  momentum at each periodic image of a winding loop.
- Grouping segments by length reduced exact projections from 1,331,416 to
  750 for 376 queries on the mixed-length fixture. On a uniform example
  bidirectional matching used 14,988 projections compared with 14,484
  before grouping. In a 46³ noise field the peak tracked allocation for
  persistence fell from 88.95 to 20.03 MiB.
- On the updated main branch, computed species masses failed in both
  deposition roles. Reuse the existing selector, alignment checks and
  particle column reader. With common velocities in two regions, the
  largest residual of neutral plus ionized relative to total hydrogen was
  below 4.5 × 10⁻¹⁵ of the respective peak flux. In one region independent
  velocity weights changed the weak neutral lateral rate by about 36%.
- Integrating the angular momentum budget exposed a missing mesh
  origin in three disk comparisons. Keep that origin and distinguish
  crossing velocity from the velocity used to carry angular momentum.
  Reuse the trajectory timeline reader, including gaps and saved result
  references. After merging the halo history updates, both sets of
  public routes and guides were present.
- For 256 directed sections with uniform flow and independent motions,
  errors against analytic disk, triangle and lateral rates were below
  2.13 × 10⁻¹⁵ of the respective characteristic scales. Independent
  component growth on 192 small grids reproduced 1,536 finite positive
  pairs. All perturbed height diagrams admitted a matching within
  the input perturbation plus 2 × 10⁻¹⁴. Only 78 zero-cut forests kept
  exactly the same set of grid locations.
- Avoid expanding flattened cell IDs for strided interpolation and
  uniform leaf assignment. Four controls previously restored between
  22 and 369 indices per run. After the change, 625,580 samples and
  deposits agreed with the previous weights. Tracked peak allocation on
  a masked 128³ profile fell from 26.47 to 8.48 MiB. All 216 measured
  entries agreed with the main mesh routines, including missing values.
- All 169 filament tests passed. A wider run passed 528 tests and
  each interpreter from 3.11 through 3.14 passed 280 integration tests.
  With table support the fast run passed 8,947 tests with 71 deselected.
  The complete run passed 9,018, including all fast cases and snapshot
  tests, with no skips. The counts overlap. Both distributions passed
  installed replay. Metadata, lock, lint, typing, paired guides and the
  392-entry catalogue passed validation.
