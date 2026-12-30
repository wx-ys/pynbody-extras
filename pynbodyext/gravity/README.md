# Particle gravity

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md) · [Example](../../examples/gravity_solvers.py)

## Start with a snapshot

Build the optional native extension using the [installation guide](../../README.md#installation).
If import raises `NativeExtensionWarning`, check `GRAVITY_NATIVE_AVAILABLE`.

```python
from pynbody.array import SimArray
from pynbodyext.gravity import calculate_acceleration, calculate_gravity, calculate_potential, prepare_gravity

phi = calculate_potential(sim)
acc = calculate_acceleration(sim, method="direct")
field = prepare_gravity(sim, method="fmm", multipole_order=5, theta=0.45)
points = SimArray([[0.5, 0, 0], [2, 0, 0]], "kpc")
r = field.evaluate(points, quantities=("potential", "acceleration", "tidal"))
print(r.acceleration.units, r.diagnostics["m2l"])
```

For a single query, `calculate_gravity(sim, points, method=...)` returns both
potential and acceleration. Use `quantities="tidal"` to request just the
acceleration Jacobian, $T_{ij}=\partial a_i/\partial x_j$. Its last two axes
are symmetric. Unrequested entries of `GravityResult` are `None`.

Snapshot results are physical SimArrays in km²/s², km/s² and s⁻². Bare input
lengths use the source position unit. Unit-bearing points, softening, box,
mesh origin, split length, cutoff and patch dimensions convert in the source
snapshot's context. A common length may be a scalar unit string such
as `softening="50 pc"` with a specified kernel. A comoving position in kpc a/h has physical length
$x a/h$ kpc. The adapter supplies $G$ and the corresponding powers of the
length factor. It adds no Hubble flow or cosmological integration terms.
Diagnostics including `mean_density` and force bounds use source units.

`prepare_gravity` takes a copy and fixes the epoch and unit system. Results
are detached from the snapshot. A one-shot call can borrow arrays and
returns a result linked to the source snapshot. Keep borrowed data unchanged
until the call finishes. Rebuild a fixed field after changing the sources
or moving to another coordinate frame.

## Select the physical problem

| Method | Boundary | Main use |
|---|---|---|
| `tree` (default) | Isolated | Cached Barnes–Hut tree for particles or a few probes |
| `direct` | Isolated without a box | Small reference samples and exact pair laws |
| `direct` with `box_size=L` | Nearest image | One displacement per source, with no other copies or background |
| `fmm` | Isolated | Dual-tree cell interactions and local expansions for many targets |
| `ewald` | Periodic | Reference sum of real images and conjugate Fourier pairs |
| `tree_ewald`, `fmm_ewald` | Periodic | Screened tree or FMM with a mesh-free reciprocal sum |
| `pm` | Periodic by default | Resolved mesh field, with an isolated option below |
| `p3m`, `treepm`, `fmmpm` | Periodic | Shared long field with linked-cell, tree or multipole short interactions |

Every periodic method needs the side `box_size` of a **cubic** box. Supplying
a box asserts that the given distribution is the one to repeat. For the
total cosmological field use the whole parent volume and every gravitating
component. Repeating a cutout produces a lattice of cutouts. Missing matter
cannot be reconstructed. A deliberately selected component filling the
box is useful for linear superposition. Use the same grid, origin, filter
and units for every component, and local row numbers for matched targets.

For $k \ne 0$ the periodic point solution is
$\Phi_k = -4\pi G\rho_k/k^2$. The homogeneous density is removed and
$\Phi_0=0$. The corresponding acceleration is $-\nabla\Phi$.
For a unit point mass the regular self potential is
$+2.837297479480619 G/L$. A matched particle omits only the central
interaction and keeps its finite correction and all images. The reference
also accounts for the mean of the softened Green function. Isolated gravity
uses zero potential at infinity. A periodic potential and its zero point
cannot be used as an isolated escape energy.

## Use numerical arrays or a fixed field

```python
import numpy as np
from pynbodyext.gravity import Gravity, KernelKind

rng = np.random.default_rng(31)
x = rng.random((4096, 3))
m = np.full(len(x), 1 / len(x))
h = np.linspace(0.001, 0.004, len(x))
g = Gravity(x, m, h, KernelKind.Spline)
probes = rng.random((32, 3))
ref = g.solve(probes, method="ewald", box_size=1, tolerance=1e-13)
solver = g.prepare("treepm", box_size=1, mesh=64, assignment="pcs",
                   theta=0.45, multipole_order=5, threads=4)
value = solver.evaluate(probes)
rows = np.array([12, 0, 12])
subset = solver.evaluate(x[rows], source_indices=rows, target_softening=h[rows])
print(np.linalg.norm(value.acceleration - ref.acceleration) / np.linalg.norm(ref.acceleration))
```

`Gravity` takes its own copies. All numerical inputs use consistent units and
$G=1$. Keep its arrays unchanged after construction. Use `solve` for a
one-shot query or retain the prepared object for different target batches.
The default tree is still lazy and individual tree overrides leave its
configuration intact. The existing `direct_*` and `tree_*` methods remain
available. See [array ownership](../../docs/adr/0038-native-array-ownership.md).

- Omit positions to evaluate all sources with their own lengths and remove
  self interactions. Explicit `(M, 3)` coordinates denote external probes
  even if a source shares that location.
- A `source_indices` entry of −1 marks an external point. Other entries
  must match a source row with identical coordinates in the source chart.
  Matching selects the central term to exclude. Supply `target_softening`
  separately to use a target length. Both arrays have one entry per target.
- Each particle pair uses $h=\max(h_s,h_t)$. `KernelKind.Spline` uses
  the full compact support radius. `KernelKind.Plummer` uses
  $1/\sqrt{r^2+h^2}$. Select a kernel when supplying lengths.
  A distinct, unsoftened, coincident massive point gives divergent
  potential and undefined force. Zero-mass sources contribute nothing.
  Preserve enough coordinate precision to resolve the closest pair.
  The periodic particle kernels retain subtraction roundoff across faces.
  This cannot recover coordinates that were already rounded together on
  input. Keep original coordinates when checking a near neighbour.

## Choose accuracy controls

### Direct sums and Ewald

Use `summation="compensated"` on `direct` or `ewald` to check weak forces
between strong opposing contributions. The latter computes Fourier phases
on each pair displacement and costs $O(N M K)$ for $K$ conjugate pairs.
Standard Ewald reuses structure factors. Either path accepts mixed spline
or mixed Plummer lengths within the selected law. The real and reciprocal radii
depend on `tolerance` (default $10^{-12}$) and `split_scale` (default $L/12$).
Vary both independently. The tolerance sets tail cutoffs, with no guarantee
on relative error at a force zero. Inspect absolute errors there.
For a spline, the real sum also covers the largest pair support.
`result.diagnostics["real_cutoff"]` includes any extension across
target blocks. A later query can use a smaller radius.

### Trees and multipoles

With `tree`, vary nonnegative `theta` (default 0.7, capped at 1), `leaf_capacity` (8)
and `multipole_order` (3). Asking for potential and force together uses
one tree walk with the same pair factors and source order as separate calls.
Order 0 or 1 uses a monopole. The legacy walk
opens a cell within 0.6 widths of its geometric centre along every axis
and tests the larger of its width and source radius. It retains the Plummer
length and a mass-weighted correction for mixed lengths. This includes
the correlation with position at the default order. The tree opens if
the spread or its coupling to spatial extent is too large. The analytic tidal walk opens
cells with unequal Plummer pair lengths. At finite opening angle these
truncated observables need not be exact derivatives of each other.
See [ADR-075](../../docs/adr/0075-angular-momentum.md).

Screened walks and FMM take orders 2–5 and open cells across the cutoff,
taper and softening transitions. The FMM translates total-degree local
polynomials. Its force and tides have at most degrees $p-1$ and $p-2$.
A nonempty unblocked all-source evaluation uses symmetric opening in both
directions. This preserves net linear momentum up to roundoff in the
isolated case. Arbitrary targets and blocked self queries build a receiver
tree per batch and have no such guarantee. Changing the batch, or adding
other probes, can move the local expansion centres. This changes the
truncation error at finite `theta`. Keep the same targets together when
testing translations. To make each probe independent of the other receivers
set `block_size=1` for external queries, at extra call cost. Check tidal
errors separately as second derivatives lose two orders. Check `symmetric_walk`,
`p2p`, `m2l`, `l2l` and `l2p`. A one-sided walk reports `m2p` when used.

For sparse external probes try `target_leaf_capacity=1` or `2` with
`fmm`, `fmm_ewald` or `fmmpm`. This controls only the separate receiver
tree. It defaults to `leaf_capacity`. The result reports the effective
capacity, including the original source capacity for an unblocked self
query. Smaller leaves can reduce direct pairs but increase translations
and change the error. Parent cells still share local polynomials.
Compare the same probes against a reference before choosing a value.

For isolated `fmm`, positive `rtol` or `atol` adds an acceptance test to
the geometric one. Default `error_policy="local"` compares each interaction
with a preliminary force scale. For a conservative bound choose
`error_policy="bounded"`. It divides a force budget among disjoint source
cells and checks the result against a lower bound on the true acceleration.
It can approach direct cost. `max_acceleration_bound` covers Taylor
truncation only. It excludes floating-point error, potential and tides.
A bare `atol` uses $G$ times the source mass unit divided by the squared
length unit. A snapshot also accepts a scalar acceleration SimArray.

### Mesh and split solvers

- `mesh=64` sets cells per side. `assignment` accepts `ngp`, `cic`, `tsc`
  (default) or `pcs`. Deposit and sample with the same weights. On matched
  rows remove the actual phase-dependent mesh diagonal. Pure PM has a
  mesh resolution instead of a particle softening length.
- On a periodic mesh, `origin` fixes the grid phase. Moving the origin
  by whole periods leaves the same grid. Moving it by a fraction of a
  cell probes sensitivity to assignment. Keep the same origin when
  comparing short-range methods. The mesh reduces positions and a
  distant origin separately to retain the supplied phases.
- Periodic PM accepts `poisson="spectral"` or `"discrete"` and
  `gradient="spectral"` or `"centered"` for separate force grids.
  Odd derivative symbols vanish
  at Nyquist. `compensate=True` divides out both assignment windows and
  can amplify noise near Nyquist. It defaults off for pure PM and on
  for Gaussian splits. `interlace=True` averages matched deposit/sample
  pairs on two half-cell-shifted grids to reduce odd alias terms. Refining
  the grid and shifting the sample remain important convergence checks.
- For isolated PM pass `boundary="isolated"`, a side `box_size` and
  optional lower corner `origin`. All sources and targets must be inside
  this closed cube. A padded convolution uses the free-space kernel and
  its derivatives with a cell average at zero. It has no periodic copies,
  background subtraction, window correction or interlacing.
- For fixed orbit probes, `assignment="pcs", gradient="potential"`
  differentiates the cubic interpolant of a single potential grid
  analytically. It supports isolated and periodic PM and the mesh part
  of the three splits. The first two derivatives are continuous at
  grid knots. The mesh uses one channel per shift even with tides.
  The full self term, including subcell force and shear, is removed
  for matched targets. This option gives up pair antisymmetry and can
  increase error relative to point gravity. Check orbit energy and
  instantaneous force independently. For momentum tests use the default
  gradient. Weighted refinement is incompatible with this option.
- The split methods use a spectral long-range potential. For point masses,
  $\exp(-k^2 r_s^2)$ matches a short kernel
  $\mathrm{erfc}(r/(2r_s))/r$. Set `split_scale` to $r_s$ (default
  1.25 cells). The short potential tapers over the last tenth of the
  cutoff. Choose a fixed `cutoff` in $[5r_s,L/2]$ or estimate it with
  `tolerance` (default $10^{-9}$). Cover every spline support before
  the taper. Plummer splits require a common source length and target
  floors no larger than that length. Use Ewald for unequal Plummer
  lengths. Never add a separate periodic correction to a split force.
- `refinement=MeshRefinement(centre, width, mesh)` adds a fixed P³M patch.
  Leave room for a coarse cutoff around the weighted sample. The root
  mesh retains every source. The corrected fraction of each pair tapers
  over each outer tenth of the patch. Check convergence across that band.
  Finite mesh interpolation, including these weights, can make the sampled
  force differ from the gradient of the sampled potential.

## Plan memory and verify

Grid assignment, sampling and mesh self corrections work in bounded
row batches. Each pass reuses target positions and matched indices
across interlaced grids and tidal components. Internal grid batches
leave the receiver tree intact, so a full FMM-PM self walk still uses
symmetric opening. To split the entire solver, use `block_size`.

`block_size` bounds temporary target batches. It does not shrink the
result or the source cache. `max_mesh_bytes` defaults to 2 GiB and guards
estimated field and FFT storage, including lazy tidal fields, padding
and refinement. Set it to `None` only after checking capacity. Actual
peak memory also includes the source, results and library workspace.
`threads=0` inherits the native runtime setting. Positive counts are
ceilings capped at the CPU count. Small batches may run serially.
`fft_workers` defaults to one for zero threads and to the effective
worker limit otherwise. Avoid nesting full worker pools.

Compare probes with direct or Ewald at matched boundaries and softening.
Inspect tails, absolute errors near cancellation, finite differences
and net force for the applicable query. Recheck after changing source
concentration or the number of targets. See [benchmarks](../../benchmarks/gravity.md),
[reasons and references](../../docs/adr/0088-gravity-solvers.md),
[overlapping groups](../../docs/torque.md),
[tensor virial moments](../../docs/tensor_virial.md) and [physical fields for orbits](../../docs/orbits.md).
