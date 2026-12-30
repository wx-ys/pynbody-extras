# ADR-088 · Fixed sources and gravitational boundary conditions

[简体中文](0088-gravity-solvers.zh-CN.md) · FEAT-0098 · Proposed for human review

## Decision

Keep [Gravity](../../pynbodyext/gravity/base.py) as the array owner and
[the snapshot adapter](../../pynbodyext/gravity/pyn_gravity.py) as the only
unit boundary for particle queries. A prepared field holds one configuration
and its derived state. Queries own targets only for their duration. Keep the
default tree and each opt-in configuration separate. Never cache by mutable
array identity. Keep solver state out of recipes and record the physical
parameters, accuracy choices and method in measurements.

Put the [data contract](../../pynbodyext/gravity/_contract.py) below the
dispatcher. Keep [radial filters and means](../../pynbodyext/gravity/_screening.py)
independent of the reciprocal sum, parent grid and optional patch. Let the
existing source owner construct a weighted subset. A refinement can then
share the same pair kernels without importing the dispatcher or parent.

Share the native octree, moment translations, direct particle accumulators,
borrowed input validation and thread scope from [ADR-038](0038-native-array-ownership.md)
and [ADR-075](0075-angular-momentum.md). The Python layer selects a Green
function, builds FFT or harmonic data, manages memory and reports diagnostics.
Use the existing real FFT wave-number convention. Retain a serial C++17 path.
Profile numerical loops before moving work across the extension boundary.

The [dependency probe](../../pynbodyext/util/deps.py) resolves each new
binding on demand. An older binary can serve the existing interface even
if a new solver requires rebuilding. A missing binding, a load failure
and an exception inside the kernel have different diagnostics. The
[grid kernels](../../pynbodyext/kernels/grids.py) own row batching and
real FFT wavevectors, including odd symbols at Nyquist. Gravity and
cosmic web calculations share the frequency convention.

The P³M neighbour index owns a cell-ordered copy of the positions, masses,
variable softenings and optional patch weights. Store a common softening once.
Keep both directions of the row map to validate matched targets and schedule
a complete self query in cell order. When sources span more than one period
or require a chart origin farther than one period from zero, index wrapped
points and keep original coordinates in input order in place of the inverse
map. Recover probe offsets relative to the cell origin before culling.
An inaccurate cell choice can discard a close pair before evaluating
the precise pair displacement. The extra storage avoids an
O(N) source validation pass on each orbit probe. The cell index accepts
only targets after construction, so its geometry and its source columns
cannot diverge.

For periodic displacements, recover the roundoff of the first subtraction
with TwoDiff before removing an image shift. Otherwise, distinct coordinates
near opposite faces can give a zero separation. A positive source tree can
be reused even when a negative probe would lose precision on wrapping.
Keep such a probe as far left as half a period below zero. Include the extra
negative image layer when the screening radius requires it. Retain the
nearest-image convention for exact half-period ties. Use signed
representatives for reciprocal phases. For a refinement, the fine grid
has its own padded coordinates, while short pairs retain the parent period
and original positions.

The torque origin defines the levers. Compute periodic particle forces
and their references in the snapshot's physical chart. Translating
particles to the torque origin would change their grid phase, tree
partition and close separations. A compact isolated tree in a box
still needs one common unwrapped chart. Anchor it to a selected row
independently of the torque origin. Test the low subtraction bits
before treating a half-period displacement as exactly tied.

Share this selection and the solver diagnostics with the
[tensor virial reduction](0092-tensor-virial.md). A force moment
requires a compact receiver chart. For strictly periodic gravity,
all images already contribute to the force, so do not also constrain
the extent of the sources. Check the receiving levers after selecting
archived IDs and before recentering. Retain the original joint chart
check for nearest images. The fixed Eulerian gas volume still requires
unwrapped positions.

Cylindrical grids use one particle sampler, including the compact
axis templates of [ADR-089](0089-adaptive-expansion.md). The implicit
order-three rule has unchanged numerics and keeps its recipe identity
and stored component fields. Explicit methods and other orders add
metadata. A class-wide version change would prevent replay of the
unchanged legacy keys. Keep the adaptive reference's independent shell
sum separate from the joint potential and acceleration walk it audits.

## Boundary and gauge

An isolated potential tends to zero at infinity. A box passed to the original
direct point routine selects nearest images alone. For a periodic cube solve
Poisson's equation for the input density minus its mean. Remove the potential
zero mode too. Use a positive mass and negative isolated potential. Define
the tidal tensor as the spatial derivative of acceleration. A matched target
omits just the central bare or softened pair, retaining the finite regular
field of images and background. Coordinate coincidence alone never identifies
a particle. A box length is an explicit modelling decision. A cutout does not
recover the full simulation potential.

## Numerical alternatives and evidence

- [Bagla (2002)](https://arxiv.org/abs/astro-ph/9911025) and
  [Springel (2005)](https://arxiv.org/abs/astro-ph/0505010) split the
  long-range Gaussian Fourier operator from its short-range complement.
  Compensate both assignment and sampling windows when requested. Check
  anisotropy over subcell offsets, including the force transition.
- [Harnois-Déraps et al. (2013)](https://arxiv.org/abs/1208.5098) examine
  two mesh scales and local pair corrections. Multiple levels need matching
  kernels, overlap guards and independent convergence checks. Compare with
  adaptive tree work on concentrated samples before paying for extra grids.
- [Springel et al. (2021), §§2–3](https://arxiv.org/abs/2010.03567) discuss
  subtracting the mean, finite periodic corrections and derivatives for
  higher moments. Keep direct lattice sums independent of mesh assignment.
  Trilinear interpolation of separate potential and force tables introduces
  a resolution floor. Test analytic real derivatives and reciprocal structure
  factors before adopting a dense correction table. A mesh split replaces
  the reciprocal sum. Adding a second periodic force would count it twice.
- [Dehnen (2002)](https://arxiv.org/abs/astro-ph/0202512) derives mutual
  Cartesian interactions. Translate into local expansions with a common
  total Taylor degree so reversing a pair reverses its force. The existing
  factorial-scaled moments fit this convention. Spherical harmonics save
  coefficients at high order for harmonic fields, but the Gaussian short
  kernel is nonharmonic. Cartesian coefficients also cover softened forces.
- [Dehnen (2014)](https://arxiv.org/abs/1405.2255) uses multipole power
  and a preliminary force scale for error estimates.
  [Bernard et al. (2026)](https://arxiv.org/abs/2602.05804) study symmetric
  opening with parallel work on separate targets. Bound the geometric
  expansion domain even under relative acceptance. State the distinction
  between an acceptance estimate and a global tolerance, especially at
  cancellation points. Only a symmetric self evaluation can make a momentum
  claim. Measure drift independently of agreement with a reference.

The [numerical studies](../../benchmarks/gravity.md#numerical-studies)
compare independent expansion bases and interpolation of the regular
point correction. The test on a face shows residual normal forces even
at high interpolation order. Retain analytic derivatives for the screened
part. The isolated experiment confirms equivalent low-order truncation
in Cartesian and spherical bases. Revisit harmonic storage if expansion
order increases for the Laplace kernel.

## Reuse and error control

Prepare the copy of the particles, epoch and units together for snapshot
queries. A one-shot call may borrow the inputs. A cached tree or mesh never
observes subsequent edits to a snapshot. Convert user lengths to that epoch
and leave numerical diagnostics in the original solver units. Physical
orbit callbacks instead fix positions in kpc, masses in solar masses and
accelerations in (km/s)²/kpc.

Use compensated pair sums for small cancellation tests. A compensated
reciprocal reference phases individual displacements before summing
masses. This costs one evaluation per pair and mode. The standard path
stores structure factors and uses conjugate symmetry and trigonometric
recurrences for consecutive modes. Retain the independent direct real
image sum and vary both truncation radii when checking convergence.

In an isolated Barnes–Hut query, use the legacy acceptance criterion,
mixed-length correction and derivative order once for potential and force.
Share the pair accumulator with direct summation. Walk independent target
leaves in spatial groups for locality. Keep original output rows and
per-target source order. The separate tidal walk retains its own opening
criteria across softening transitions. The screened walk and tidal walk
share this target scheduler, with per-worker interaction counts. Reuse a
receiver tree only when rows, positions and pair lengths match the source.

Keep the original tree on both sides of an unblocked self interaction.
An external batch may have fewer points and a different density. Its leaf
capacity can be tuned independently to reduce the number of close pairs.
For an individual receiver with unit weight, the expansion centre equals
the target exactly. Only rows through derivative order one or two contribute
there. Retain the full degree of the source for the potential. A single
leaf per point still permits shared expansions on parent nodes.

For isolated FMM let $r$ be the distance between expansion centres, $R$
the sum of the two enclosing radii and $q=R/r<1$. For a total degree $p$
the force remainder bound from [Dehnen (2014), equation 10](https://arxiv.org/abs/1405.2255)
is $M_s(p+1)q^p/(r-R)^2$ in solver units. Apply it only outside spline
support or at constant pairwise Plummer length. In the latter case the
extended separation is at least $r$. A bounded pass assigns a fraction
$M_s/M$ of the absolute plus relative budget to each accepted source.
The sources are disjoint for each receiver. The accumulated bound $E$
gives the lower force scale $\max(0,|a_{\rm approx}|-E)$. If that scale
fails the requested test, repeat with the certified scale. Make both
directions pass for a symmetric self walk. Floating-point error, potential
and tidal truncation require separate checks. The cheaper local indicator
does not bound the accumulated error.

## Differentiating a fixed grid potential

The default samples grid forces with the mass assignment weights. Odd
force kernels give pair antisymmetry with a residual relative to the
gradient of the sampled potential. For a fixed orbit field, store just
the potential and differentiate the cubic gather weights once or twice.
Keep source weights fixed, even on the diagonal. Subtract the resulting
self force and shear. This retains continuity through second derivatives
across grid knots and gives up pair antisymmetry. Reject this choice with
weighted patches whose position-dependent weights would need their own
derivatives. Check [angular, gradient and energy tests](../../tests/test_gravity_derivatives.py).

## Local resolution

Keep the parent mesh on the entire supplied distribution. An optional
P³M refinement redistributes short work only. Each particle has a fixed
weight w in [0, 1], with a smooth transition on each outer tenth of the
cube. A pair retains fraction 1 − wᵢwⱼ of its coarse short field. The
remaining fraction uses a finer short sum and the difference between the
fine and coarse long filters on a common local lattice. Restore the finite
zero mode of this difference and correct both regular self terms. A full
coarse cutoff separates the weighted cube from its replicas.

These are interpolation weights on force, potential and tensor separately.
The force conserves pair antisymmetry. It need not be the exact derivative
of the interpolated potential at finite resolution. Check both momentum
and transition errors. A single fixed patch suits repeated measurements of
one overdensity. It costs a second field and may not help if most pairs are
still within the fine cutoff. Keep the original mesh and tree options.

## Consequences

Compare like kernels, gauges and targets. Keep convergence controls distinct
from mesh resolution, peak memory and traversal accuracy. Use physical lengths
or one consistent comoving length including the box, softened lengths and
split scale. Snapshot conversion supplies the physical factors of G and scale
factor. This calculation does not integrate the cosmological equations of motion.
An implementation choice is accepted only with tests against isolated direct
sums and converged periodic sums, coverage notes and native review.
