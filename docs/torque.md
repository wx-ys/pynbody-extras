# Where did the angular momentum go?

[简体中文](torque.zh-CN.md) · [Runnable example](../examples/torque_budget.py) · [Measurement index](../pynbodyext/properties/README.md) · [Methods and references](adr/0075-angular-momentum.md)

Start with the question. A negative torque on gas inside 5 kpc says that one
force is removing angular momentum along the chosen axis **at this instant**.
The angular momentum of tomorrow's inner gas also depends on which material
entered, left or changed mass. Even the sign of that change can differ.

| Question | Measurement | First diagnostic |
| --- | --- | --- |
| Which source is acting on these particles? | `GravitationalTorque` | Compare acceleration and torque to a direct subsample. |
| Which groups exchange angular momentum? | `TorqueMatrix` | Check membership, diagonal and reciprocal defects. |
| How did the same objects change? | `angular_momentum_budget` | Check ID coverage, cadence and mass changes. |
| How did a region change? | `mode="eulerian"` | Choose observed membership or independent surface transport. |

## Measure the torque on a selection

Use a snapshot `sim` with physical or convertible `pos` and `mass`. The
following example assumes a centred galaxy with disc normal +z, families
`star`, `gas`, `dm` and `bh`, and known Plummer lengths. Replace those
lengths with the ones appropriate to the data. Particle gravity requires
the [native extension](../README.md#installation).

```python
import numpy as np
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import GravitationalTorque, TorqueMap, TorqueProfile

inner_gas = FamilyFilter("gas") & Sphere("5 kpc")
sources = {"stars": "star", "gas": "gas", "halo": "dm", "central": "bh"}
lengths = {"star": "100 pc", "gas": "80 pc", "dm": "250 pc", "bh": "100 pc"}
measure = GravitationalTorque(
    sources, target=inner_gas, axis=(0, 0, 1), softening=lengths,
    method="tree", theta=0.5, check=256,
)
edges = np.linspace(-5, 5, 101)
recipe = Pipeline({
    "particles": measure,
    "rings": TorqueProfile(np.linspace(0, 5, 21), source=measure),
    "map": TorqueMap(edges, edges, source=measure),
})
result = recipe.run(sim)
t = result.value["particles"]
k = t.sources.index("stars")
print(t.total[k], t.total_projected[k], t.overlap[k])
print(t.errors["stars"].torque.relative_rms)
```

Omit `sources` to split by the particle families present. A family sequence,
such as `["star", "dm"]`, keeps that order. Named sources and targets can use
`"all"`, a family name, an active-view Boolean mask or a filter. A source may
also be a [potential model](orbits.md). A named family with no particles
contributes zero. An unknown family name is an error.

`target=` restricts receivers alone. A calculator's outer `.filter(...)`
restricts **both** catalogues. Apply any transform to the common calculation.
All selections see the same coordinates. `center=` sets the torque origin in
kpc without translating filters or fitted fields. Use filter centres in the
input coordinates. Measure all snapshots in a common inertial basis before
applying the time-dependent observer described below.

### Read the signed quantities

For source s and target i, the lever is **r**ᵢ = **x**ᵢ − **C**. The specific
torque is **r**ᵢ × **a**ᵢₛ and the extensive torque is that vector times mᵢ.
Dot with the normalized `axis` to obtain a signed component. Positive means
gain along that axis. Reversing the axis reverses the sign.

| Field | Shape | Physical units |
| --- | --- | --- |
| `acceleration` | (source, target, 3) | (km/s)²/kpc |
| `specific`, `specific_projected` | (source, target, 3), (source, target) | (km/s)² |
| `torque`, `projected` | same shapes | Msol (km/s)² |
| `total`, `total_projected` | (source, 3), (source,) | Msol (km/s)² |

`indices` refers to the active view. A massless tracer has a well-defined
acceleration and zero extensive torque. The result is detached. Call
`t.profile(edges, geometry="spherical")` or `t.map(x_edges, y_edges, north=...)`
later without evaluating gravity again. The default profile uses cylindrical
radius about `axis`. The last bin includes its right edge. Inspect `excluded`.

Each cell contains a **sum** of vectors and a specific torque equal to the
sum divided by the cell's target mass. Never add specific torques across
cells. Empty or zero-mass cells have undefined specific values. Map rows
run along projected north and columns along north × axis. Components stay
in the original xyz basis. The map stores a total per pixel. Divide by
physical pixel area explicitly when a surface density is desired.

```python
from pynbodyext.imaging.image import ImageData

sky = result.value["map"]
image = ImageData(sky.specific_projected[k], x_edges=sky.x_edges, y_edges=sky.y_edges)
rings = result.value["rings"]
np.testing.assert_allclose(rings.mass.sum(), t.mass.sum())
```

### Choose a force estimate

- `softening=0` means Newtonian particles. A scalar, unit string, field name,
  array in active-row order, calculator or family-to-length mapping specifies
  frozen lengths. Supply a length for each active family in a mapping. For a
  pair use max(hᵢ, hⱼ). Plummer uses the denominator (d² + h²)³ᐟ². For
  `kernel="spline"` give the **full support radius**. The force is Newtonian
  beyond h. Do not substitute a smoothing length or a different convention
  without conversion. Adaptive corrections and a long-range mesh force require
  separate information.
- Match by row in a common snapshot, independently of time-tracking IDs.
  Skip only the same particle, including inside the tree. Distinct coincident
  particles need positive pair softening. Reject repeated ancestor rows.
  Overlap between source and target is normal. Within either catalogue the
  default is to reject overlap. `allow_overlap=True` reports the numbers of
  multiply selected rows. Do not add such columns or rows.
- `method="direct"` visits each source–target pair. The default tree uses
  `theta=0.5`, `leaf_capacity=8` and `multipole_order=3`. Zero opening angle
  traverses to the leaves. The order limits the derivatives used by the
  native expansion. At order 3 the acceleration includes the quadrupole,
  while order 2 has only the monopole at a centre of mass. Vary these
  parameters and the source aperture.
  The tree opens any node whose geometric centre lies within 0.6
  node widths of the target along all three axes. To protect neighbours
  outside this margin, both the width and a bound on the source radius
  about the mass centre must be smaller than min(θ, 1) times its distance.
  A spline node must clear its entire support on the near side. Plummer
  expansions retain a common pair length. For mixed lengths the solver
  expands in squared length about its midrange, including a mass-weighted
  correction and, from order 2, a position-dependent term. It checks the
  spread, the target floor and the spatial extent before accepting a node.
  Tightening θ also tightens these tests below 0.5. Widely mixed lengths
  can make direct summation competitive for a small number of targets.
  See [ADR-075](adr/0075-angular-momentum.md) for the bound and its limits.
  A small force error can dominate the transverse component that produces
  torque. `check=N` draws at most N targets without replacement using seed
  zero. `check_indices` gives the active rows. `errors[name]` retains absolute
  errors and ratios by target, RMS error and the ratio of vector norms over
  the entire sample. A zero reference has undefined relative error.
  For example, a nearly symmetric set of 4,096 source pairs gave a median
  acceleration error of 0.020% but a specific torque error of 85% at θ = 0.5
  over twelve orientations. At θ = 0.25 the torque error was 4%. These
  figures are sample dependent. For a weak signal, check the torque itself
  against direct sums and repeat at smaller θ. If large terms cancel, also
  compare the signed total for the same selection.
- With `box_size` in kpc, levers use the nearest image about the origin.
  Isolated `tree` and `fmm` need one common chart spanning less than half
  the cubic period on each axis. `direct` can use pairwise nearest images
  for wider selections. The half-box tie is conventional and pair
  displacements can differ from the difference of the two levers.
- Keep the force field fixed when changing `center`. The periodic solver
  and its reference use the original snapshot axes and physical positions.
  Only the levers change, possibly switching image. The mesh phase stays
  fixed. A compact isolated tree with a box unwraps around the first
  selected row. Recompute earlier torque measurements to use this
  convention. Both torque recipes carry signature version 2.
- For a periodic lattice select `ewald`, `tree_ewald`, `fmm_ewald`,
  `pm`, `p3m`, `treepm` or `fmmpm` with an explicit `box_size`.
  Even a compact source group then includes all its images. A selection
  represents exactly that repeated component. A cutout lacks the rest of
  the parent box. Use `mesh`, `assignment` and `interlace` for mesh
  solutions and `split_scale` for a split kernel. Pure PM needs zero
  particle softening. Split Plummer meshes need a common source length.
  See the [gravity contract](../pynbodyext/gravity/README.md).
- Check `boundary` and each source's `solver_info`. With `check=N`,
  `check_method` is Ewald for periodic methods and direct otherwise.
  PM errors then include the difference between the assigned field and
  point gravity. Larger sampling runs can make this reference expensive.
- With tracked velocities, [tensor virial analysis](tensor_virial.md)
  can reuse the measured force on a compact receiver group. For periodic
  solvers the other sources may span the full box. Force diagnostics
  still refer to the parent selection.

For a smooth comparison fit in a centred, unwrapped frame. The model sees
the original coordinates. Its own smoothing and truncation determine the
field. This example compares the same target rows.

```python
from pynbodyext.properties import PotentialExpansion

fit = PotentialExpansion(scale_radius=5, nmax=8, lmax=4).filter(FamilyFilter("dm"))
smooth = GravitationalTorque({"halo": fit}, target=inner_gas)(sim)
direct = GravitationalTorque(
    {"halo": "dm"}, target=inner_gas, method="direct", softening=lengths,
)(sim)
print(smooth.compare(direct)["halo"].torque.relative_rms)
```

A detached `PotentialModel` also works. Its fitted mass is known. Its member
rows are unavailable, so counts and overlap with the target are −1 and
individual self exclusion is impossible. A model fitted to the target may
include its own density. Avoid counting the same matter via both a fit and
particles. Use a fit calculator for a replayable recipe. Large literal masks
and coefficient arrays may require storing the result or model separately.

## Check exchange without forcing cancellation

```python
from pynbodyext.properties import TorqueMatrix

disc = FamilyFilter("star")
central = Sphere("3 kpc")
groups = {"inner": disc & central, "outer": disc & ~central, "rest": ~disc}
exchange = TorqueMatrix(groups, method="direct", softening=lengths)(sim)
print(exchange.targets, exchange.sources)
print(exchange.projected[0, 1], exchange.projected[1, 0])
print(exchange.complete, exchange.conservation_expected, exchange.relative_defect)
```

Use direct sums on manageable selections. The matrix evaluates each source
once on the target union and reduces one column at a time. Its particle
workspace scales with the selection and the tree. A particle-by-particle
interaction matrix is never materialized. Use `targets={...}` for rectangular
comparisons or smooth fields. Row i receives torque from column j. All
entries share one origin. Moving it by d changes each torque by −d × **F**.

For matched catalogues, `reciprocal_rows` locates the row of each source
by exact membership even if the order differs. After this alignment the
torque defect is Dᵢⱼ = Tᵢⱼ + Tⱼᵢ. Its diagonal is twice the self torque.
`force_defect` is the corresponding force sum. `relative_defect` divides
|Dᵢⱼ| by the sum of the individual target torque magnitudes in both
directions. A zero denominator yields NaN. Unmatched catalogues return
`None` for reciprocity diagnostics.

`complete` means that each catalogue partitions the active view exactly once.
`conservation_expected` additionally requires a membership match, one compact
chart and direct or fully opened central forces. Antisymmetry follows from
(**r**ᵢ − **r**ⱼ) × **F**ᵢⱼ = 0 for every pair. A one-sided tree may violate it.
The periodic field is generally noncentral and sets
`conservation_expected=False`. Symmetric FMM linear momentum does not
guarantee angular momentum balance between arbitrary groups. Compare
with the matched reference before interpreting a small transfer.
Completeness within a cutout says nothing about tides from outside.

## Audit an interval

Pass `id_field="iord"` to record exact integer IDs and input velocities.
The ID field may belong to a single target family. Use one stable namespace.
An ID can track a numerical element without tracing the same gas after
refinement, mass exchange or star formation.

The following two epochs come from the [analytic example](../examples/torque_budget.py).
The time axis is physical. The example supplies its own angular frequency
in km/s/kpc.

```python
from pynbody.array import SimArray
from examples.torque_budget import EPS, OMEGA, binary
from pynbodyext.properties import angular_momentum_budget

phases = [0.0, np.pi / 2]
times = SimArray(np.asarray(phases) / OMEGA, "kpc s km^-1")
star = GravitationalTorque("dm", target="star", id_field="iord",
                           method="direct", softening=EPS)
frames = [star(binary(phase)) for phase in phases]
budget = angular_momentum_budget(frames, times, ids=[101])
print(budget.delta, budget.terms["gravity"], budget.residual)
print(budget.valid, budget.coverage, budget.gravity_samples)
```

Times default to Myr when bare. Supply one strictly increasing time per epoch,
including explicit gaps. A snapshot mapping is sorted by snapshot number.
A sequence uses positional numbers. A jump in snapshot numbers alone does
not insert a gap. Use `None` for an unavailable measurement. With a detached
branch table, use `angular_momentum_budget(table, times, label="torques")`.
`flux_label="surface"` can read the matching column of the same timeline.
Inspect `reasons`, `receipts`, `surface_reasons` and `surface_receipts`.

Existing `ParticleSample(..., fields={"mass": "Msol"})` results and
`particle_trajectories` work too. Keep the default `include_velocity=True`.
Position-only [halo histories](splashback.md) lack the velocity required
for angular momentum. Both sample mappings and assembled tracks raise
`ValueError` for this omission. A measured zero velocity is valid.
For manually assembled tracks, keep snapshot numbers strictly increasing
and include a status and reference per output (use `None` if appropriate).
Use a boolean presence mask without masked entries. Set absent rows to
`False` and keep gaps on the time axis.
Supply independent force terms as needed. The membership of a
track-based region is limited to the original query IDs. Use a complete
query universe or measure the whole region at each epoch.

### Decide which matter to count

- **Fixed cohort** (default). Pass `ids=` or use the original track queries
  or the first available torque sample. Every requested ID must be present at
  both endpoints. `coverage` reports the fraction found. A partial stock is
  observable but its interval prediction and residual are undefined.
- **Observed region**. Set `mode="eulerian"` and measure the spatial selection
  independently at each epoch. Observed entries contribute their final L and
  exits remove their initial L. Gravity and frame terms use common IDs only.
  External rates and impulses must refer to this same population. `entered`
  and `exited` can include formation, deletion or selection changes. Two
  snapshots cannot establish a crossing time or detect every return.
- **Control volume**. In Eulerian mode give `fluxes={snapshot: flux, ...}` or
  a signed `impulses["boundary"]`. Integrate gravity and other rates over the
  whole region at each endpoint. Replace the observed membership term with
  the measured transport. `membership` and `mass_change` remain diagnostics.
  Supply an independent volumetric source as `torques["mass"]` or
  `impulses["mass"]` when supported. This avoids charging advected mass twice.

A sequence of fluxes uses increasing snapshot order. Include `None` for an
unavailable epoch. Even if every surface is missing, the observed stocks
and membership are retained. Boundary transport stays unknown unless a
recorded boundary impulse is supplied. There is no fallback to membership.

For persistent IDs outside the control-volume convention, use
Δ(m **j**) = m̄ Δ**j** + Δm **j̄**. The mass term is the second term, evaluated
for each particle. This finite identity does not determine the momentum of
material gained or lost between outputs. Supply a recorded mass contribution
to override it. All applied contributions are extensive.

### Distinguish sampled rates and recorded updates

In `torques` supply named totals of shape (N, 3) with physical torque units.
Trapezoids use the actual time steps. In `impulses` supply (N−1, 3) amounts
with angular momentum units. All inputs use common inertial components
about the moving origin. Give a channel only once. A recorded contribution
**replaces** a same-named estimate. Use `"gravity"` for the sum of all
gravitating components. Preserve the individual sampled estimates in
`gravity_by_source` and the sampled totals in `quadrature`. Use a separate
name such as `"feedback"` only for an independently measured force.

A force channel can carry a log of actual velocity kicks. For each update
supply its own physical time, instantaneous mass, lever about the instantaneous
origin and velocity increment due to that force. A repeated ID is expected.
Here two recorded 1 km/s kicks on a 2 Msol particle give 4 Msol kpc km/s
along +z. The example illustrates the log format independently of the binary.

```python
kicks = {
    "time": SimArray([0.25, 1.0], "Myr"),
    "ids": [101, 101],
    "mass": SimArray([2.0, 2.0], "Msol"),
    "lever": SimArray([[1., 0, 0], [1., 0, 0]], "kpc"),
    "delta_velocity": SimArray([[0., 1., 0], [0., 1., 0]], "km s^-1"),
    "complete": [True],
}
# For matching observations at 0 and 1 Myr, pass impulses={"feedback": kicks}.
```

The sum uses m **r** × Δ**v** for events in (t₀, t₁], assuming each output
includes updates at its timestamp. Use the same time convention at both
ends. Edges are compared in the event clock without a tolerance. For
updates near a boundary, supply both time arrays in the same units and
precision. For full-volume budgets replace `ids` with a Boolean `inside` flag per
event evaluated at that time. Otherwise the log is filtered to persistent
IDs. Provide a scalar or per-interval `complete` flag when known. False
invalidates the interval. An empty interval has unknown support unless
explicitly marked complete. A nonempty log without flags can be summed
but its completeness is unverified. Inspect `kick_coverage`. Velocities
differenced between ordinary snapshots do not separate the forces.

### Specify the observer

Use continuous physical positions, velocities, times and axes. Convert
cosmological velocity conventions before comparing epochs. Length-unit
conversion alone does not add a Hubble velocity. Recentring or independently
rotating each input snapshot can erase the frame history.

1. Let **C** be `center`, **U** be `frame_velocity`, **r** = **x** − **C**,
   **u** = **v** − **U** and **L** = Σ m **r** × **u**. These two observer
   parameters are independent. Both default to zero for tracks. Torque
   results already supply **C**.
2. The translation estimate is −**R** × Δ**U** − (Δ**C** − Δt **Ū**) × **P**.
   Use **R** = Σ m̄ **r̄** and **P** = Σ m̄ **ū** for common IDs. For a full
   volume use the endpoint means of Σ m **r** and Σ m **u** instead.
   Inspect `displacement_error` for unresolved motion or inconsistent boosts.
3. `basis` has right-handed orthonormal rows Q. The reported stock is
   Q **L** − Q Σ m **r** × (**Ω** × **r**), with `omega` in input axes.
   Zero spin reports physical velocities in the chosen components. Set
   `omega` for co-rotating velocities. Supply compatible Q and Ω yourself.
   Express interval vectors in the final basis. The rotation term contains
   ΔQ **L**₀ and the change of the negative spin correction. This endpoint
   transformation needs no separate fictitious-force term.
4. For periodic tracks supply `box_size` in kpc, constant or per epoch.
   Torque samples already supply their periods. A continuous `center`
   override must agree modulo the box. Inspect `center_jumps` and
   `image_jumps`. A half-box change in any fractional component of the
   centre or a matched lever invalidates that interval. Finer sampling or
   pre-unwrapped coordinates may still be necessary.
   Unwrap a surface and its samples together about their own centre before
   calculating flux. The two centres must agree modulo the period.

### Measure transport and stresses

```python
from pynbodyext.properties import angular_momentum_flux, triangular_surface

mesh = triangular_surface(
    [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]],
    [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
)
flux = angular_momentum_flux(
    mesh, SimArray([1., 2., 3.], "km s^-1"), SimArray(2., "Msol kpc^-3"),
    pressure=SimArray(3., "Msol km^2 s^-2 kpc^-3"),
    magnetic_field=SimArray([2e-6, 0., 1e-6], "g^1/2 cm^-1/2 s^-1"),
)
assert flux["closed"] and flux["outward"]
```

Use physical constants, face samples or grids. The `AngularMomentumFlux`
postprocessor accepts a pipeline with `surface`, `velocity`, `density`
and optional `pressure`, `magnetic_field`, `surface_velocity`. The existing
`surface_transport` also supplies advection at zero boost. For older results
with no stored origin the budget assumes zero. Recompute if the origin differed.

For outward normal **n**, area A and boundary velocity **w**, the angular
momentum leaving the volume per unit time is
Σ ρ A [(**v** − **w**) · **n**] (**r** × **u**).
Subtract this net rate. Add the torques Σ A **r** × **t** with traction
**t** = −P **n** for isotropic gas pressure and
[**B** (**B** · **n**) − |**B**|² **n**/2] / (4π) for Gaussian magnetic stress.
Exclude magnetic pressure from P. Supply **w** independently for a moving
surface. It does not determine the carried velocity.

Centroid sampling estimates continuous fluxes. A mean velocity field does
not contain unresolved velocity correlations. Inspect each field's supported
area in `surface_coverage`. A positive partial area contributes only the
measured part, with no rescaling. Zero support leaves that term unknown.
`surface_verified` checks directed edge pairing and positive signed volume
on each edge-connected shell. A single inward shell fails this check. An open patch or an older raw
transport record cannot certify a closed budget. Verify the volume selection,
component orientations, cavities and mesh resolution independently.

### Verify the sign with a translating volume

The tetrahedron above has volume 1 kpc³. Fill space with a uniform flow of
density 2 Msol/kpc³ and let the tetrahedron move 1 kpc along x. Keep the
angular momentum origin fixed. One sample of mass 2 Msol at the volume
centroid integrates the stock exactly, since the integrand is linear in
position. Give it a different ID at each endpoint. Net pressure torque is
zero. The exact change is 2 Δ**x** × **v** = (0, −6, 4) Msol kpc km/s.
Counting membership again would double the prediction.

```python
import pynbody
from pynbodyext.properties import ParticleSample

sample = ParticleSample([1, 2], fields={"mass": "Msol"})
velocity = SimArray([1., 2., 3.], "km s^-1")
moving = SimArray([1., 0., 0.], "km s^-1")
states, surfaces = [], []
for i in (0, 1):
    vertices = np.asarray(mesh["vertices"]) + [i, 0, 0]
    patch = triangular_surface(vertices, mesh["faces"])
    state = pynbody.new(gas=1)
    state["pos"] = SimArray([vertices.mean(axis=0)], "kpc")
    state["vel"] = SimArray([np.asarray(velocity)], "km s^-1")
    state["mass"] = SimArray([2.], "Msol")
    state["iord"] = np.array([i + 1])
    states.append(sample(state))
    surfaces.append(angular_momentum_flux(
        patch, velocity, SimArray(2., "Msol kpc^-3"),
        surface_velocity=moving, pressure=SimArray(3., "Msol km^2 s^-2 kpc^-3"),
    ))

region = angular_momentum_budget(
    states, SimArray([0., 1.], "kpc s km^-1"), mode="eulerian", fluxes=surfaces,
)
np.testing.assert_allclose(region.terms["boundary"], [[0., -6., 4.]], atol=1e-12)
np.testing.assert_allclose(region.residual, 0, atol=1e-12)
assert region.valid.all() and region.surface_verified.all()
```

## Read a residual

Compare `delta` to `predicted`, the sum of `terms`. The unassigned
`residual` is their difference. The dimensionless `relative_residual`
divides its magnitude by |Δ**L**| + Σ |term|. A zero scale gives NaN.
`valid` only indicates usable inputs under the chosen conventions. Check
coverage and force errors even when it is true. `budget.cumulative()` stops
at the first invalid interval. Restart with `start=` at a later epoch index.

Run `uv run --no-sync python examples/torque_budget.py --output .cache/torque-demo`
to produce a signed map, an annular profile and a time-sampling check. The
example compares a circular binary with its analytic torque integral. One
quarter-orbit interval misses 21.46% of the true angular momentum change.
Eight equal intervals miss 0.321%. These percentages use |Δ**L**| alone
as their denominator. See [validation notes](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0085/en.md) for
particle cutouts and limitations. Missing feedback, fluid stresses, sampling
error and omitted sources may all contribute. A residual cannot identify
their separate effects.
