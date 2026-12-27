# ADR-077 · Spatial filament definitions and oriented transport

[简体中文](0077-filaments.zh-CN.md) · [FEAT-0087](../work/FEAT-0087/en.md)

Implemented in PR #173, 2026-12-27.

## Decision

Use three postprocessors with the existing single upstream value contract
(ADR-014). Combine shared inputs with `&`. Use a named Pipeline for
distinct outputs. A detached graph is a
portable mapping of physical coordinates, integer incidence and branch
arrays. Keep numerical work independent of calculator and storage code
(ADR-067). Grid layouts, image orientation, particle deposition, sampling,
threshold group selection and oriented surface budgets keep their owners.
Mesh and filament surfaces share one private crossing, advection and
coverage implementation within the postprocessor family. Distinguish
the velocity of a boundary from the velocity of the angular reference
frame. Retain the angular origin for mesh budget checks. Look up saved
graphs, gaps and receipts through the same timeline reader as trajectories.
No change to the graph engine, replay format or native interfaces is needed.

Use the aligned mass field protocol of ADR-078 in ParticleDeposit for
extensive species masses and mass-weighted velocities. The consumer
owns the selection. Existing bin membership and kernels handle assignment
without attaching intermediate columns to the snapshot. A fixed surface
and one velocity field give additive advective rates across a complete
mass partition. Interpolating independently estimated velocities can
break this identity.

## Which filament?

- A **geometric** spine thins a superlevel mask, preserving local foreground
  and background connectivity. End protection and directional order affect
  its position. A mask can retain a sheet or cavity.
- A **ridge** is a local transverse density maximum. Evaluate a smoothed
  physical Hessian and score the candidate by scale-normalized curvature.
  Start with a quadratic step in its normal subspace. A single Taylor
  expansion can overshoot a shared cell face from both sides. Refine
  the transverse maximum of a tensor-product quadratic on the same
  stencil, holding the eigenvectors fixed. Keep the first estimate with
  `refined=False` if the iteration leaves the stencil, loses negative
  normal curvature or fails to settle. The result remains a local grid
  estimator with sampling error. It does not iterate a point cloud.
  A tilted tube can produce extra tracks when the axial second difference
  is slightly negative on its outer slopes. Compare the Hessian with a
  second estimate at twice the spacing in the same smoothed field.
  Require negative curvature over the leading truncation interval in
  the whole normal plane. This retains resolved weak quadratic profiles
  and allows large positive axial curvature at a saddle. Keep a supported
  fine fit with a boundary flag when the wider stencil is incomplete.
- **Persistence** here refers to zero-dimensional superlevel persistence
  on a grid graph. Elder-rule pairing gives peak prominence at merges.
  Paths on a spanning forest give representatives, with lattice and tie
  dependence. They omit higher-dimensional cycles, separatrix cancellation
  and sampling significance. Retain the pairs separately from the paths.

Preserve the method name and scale. Distinguish graph degree and critical
labels throughout. A projected crossing, a junction and a saddle may all
occur at different locations. A point-cloud estimator would need a
different support and uncertainty model. First deposit selected particles
with the existing weights, or import an independently measured graph.

## Measuring a network

Assign stable local indices, including a deterministic traversal of pure
cycles. Use minimum-image increments and physical arc length. Compare
different networks with directed segment projections in both directions.
Neither identifiers nor a match imply common particle membership over time.
Expose coverage and ambiguity. Keep missing measurements undefined.

Estimate the tangent from the two secants weighted by the opposite
interval lengths and project their finite difference into the normal
plane. For a resolved circular arc this gives its circumcircle curvature
even at unequal vertex spacing. Keep positions on the measured polyline.
Rotate the endpoint curvature vectors into the station's normal plane
before interpolation. Direct Cartesian averaging shrinks the magnitude
on a circle and can give incorrect lateral support near the focal radius.
Use the local precision of the vertex coordinates as well as the
square root of double precision machine epsilon when testing for a
fold. The curvature magnitude at a vertex is twice the sine of the
turn angle divided by the chord spanning its neighbours. Estimate
uncertainty in the angle from the relative errors of the two incident
edges and in the chord from their absolute errors. Carry this estimate
through resampling without changing the curvature itself. A fixed
dimensionless margin alone can miss the focal radius on a finely sampled
translated circle. Physical resolution and smoothing still limit the
measurement.

Use local cross sections with prescribed orientation. Axial rates compare
stations. Lateral rates use a positive outward normal and include a length
element. Use the velocity relative to the surface for crossings and the
supplied inertial velocity for advected momentum. Report support before
any interpretation of a budget. Expose independent sections and optional
nearest-branch ownership. Overlap, high curvature, incomplete data and
junctions limit the interpretation as a closed control volume. Require
three physical spatial axes for transport. A velocity channel may be
analysed as a selected two-dimensional map only.

## Comparable landmarks and widths

Keep the local full width at half contrast. Optionally measure the first
radius reaching twice a sliding background on the arc-weighted branch
profile. Require complete, unfolded support. Allow a further matching
cut on both terminal peaks and a single interior saddle. Missing labels
fail that cut. These choices address the questions of Shen et al. (2026).
Interpolated grid samples with arc weighting can differ from particle
counts accumulated in cylindrical shells.

## Evidence and alternatives

[Koch & Rosolowsky (2015)](https://doi.org/10.1093/mnras/stv1521) motivate
mask topology and pruning. [Bertrand & Malandain (1994)](https://doi.org/10.1016/0167-8655%2894%2990046-9)
give digital simplicity criteria. [Steger (1998)](https://doi.org/10.1109/34.659930)
discusses subpixel localization. [Chen et al. (2015)](https://arxiv.org/abs/1501.05303)
characterize ridges through projected gradients. [Sousbie (2011)](https://arxiv.org/abs/1009.4015)
describes persistence and topological simplification. [Shen et al. (2026), §§2.3–2.4](https://doi.org/10.1093/mnras/stag2468)
motivate the local background and tracer comparisons. [Dhawalikar & Paranjape (2024)](https://arxiv.org/abs/2402.18669)
examine smoothing and curvature bias. The implementations here are independent numerical constructions.
