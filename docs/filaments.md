# Filament skeletons, profiles and transport

[简体中文](filaments.zh-CN.md) · [Runnable example](../examples/filaments.py) · [Decision](adr/0077-filaments.md) · [Measurement index](../pynbodyext/properties/README.md)

Start with a question. Use a mask for the connectivity of material above
a threshold, transverse maxima for density ridges, or peak prominence for
a hierarchy of connected overdensities. Detect each tracer independently
when comparing networks. Hold one skeleton fixed when comparing gas and
other components at the same locations.

## A first measurement

Run `uv run --no-sync python examples/filaments.py --convergence` from
the repository root for an analytic cylinder and a resolution check.
The following smaller example uses a physical field sampled at cell centres.

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext.properties import (
    filament_skeleton, filament_frame, filament_distance,
    filament_profile, filament_transport,
)

edges = np.linspace(-5.125, 5.125, 42)
c = (edges[1:] + edges[:-1]) / 2
x, y, z = np.meshgrid(c, c, c, indexing="ij")
grid = {
    "axes": ("x", "y", "z"), "edges": (edges,) * 3,
    "density": SimArray(1 + 4 * np.exp(-(x*x + y*y) / 2), "Msol kpc^-3"),
    "T": SimArray(1e4 + 500*z, "K"),
    "values": SimArray(np.stack((-x, -y, 2 + 0*z), axis=-1), "kpc Gyr^-1"),
}
g = filament_skeleton(grid, 2, method="ridge", scales=[0.5, 0.75, 1], min_length=1)
if not len(g["length"]):
    raise ValueError("No branch survived the cuts.")
b = int(np.argmax(g["length"]))
f = filament_frame(g, b, spacing=0.25)
near = filament_distance(g, [[0.3, 0.4, 1]])
p = filament_profile(
    g, np.linspace(0, 4, 65), branch=b, density=grid, velocity=grid,
    fields={"temperature": grid}, field_keys={"temperature": "T"},
    background=1, floor_window=0.75,
)
q = filament_transport(g, grid, grid, "2 kpc", branch=b, radial_bins=32)
print(near["distance"], p["axis"]["temperature"], p["width"], p["floor_radius"])
print(q["disk"]["mass"]["net"], q["side"]["mass"]["coverage"])
```

A graph, profile or transport result is a detached mapping. Bare distances
are physical kpc. Use unit-bearing density and velocity for physical budgets.
When a field cut or density background contains `a` or `h`, its conversion
uses the measured grid column or calibrated image context. Conflicting
epoch factors raise an error. Static recipes capture any factors attached
to their scalar cuts. For a detached threshold or density background,
`cut_context={"a": 0.5, "h": 0.7}` explicitly calibrates those scalars.
It leaves grid values, coordinates and the velocity frame unchanged.
Specify lengths in physical units.
Coordinates describe the same registered physical frame in every input.
The caller supplies the origin, orientation and bulk velocity convention.
Use `reverse=True` if the traversal direction needs to change.

## Select particles once

Reuse the same deposition for detection and measurement. Here `sim` is a
centred snapshot. Use limits that contain the intended source region.

```python
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    FilamentProfile, FilamentSkeleton, FilamentTransport, ParticleDeposit,
)

xbin, ybin, zbin = [Bin1D(k, -640, 640, 64, units="kpc") for k in "xyz"]
bins = xbin @ ybin @ zbin
gas = FamilyFilter("gas")
mass = ParticleDeposit(bins).filter(gas)
velocity = ParticleDeposit(bins, "vel", weight_field="mass").filter(gas)
spine = FilamentSkeleton(
    "85 Msol kpc^-3", method="ridge", scales=[25, 38, 53],
    min_length=46, max_tangent_ratio=0.5, source=mass,
)
fields = spine & mass & velocity
profiles = FilamentProfile([0, 10, 20, 40], source=fields)
rates = FilamentTransport(20, spacing=10, smoothing=25, source=fields)
plan = Pipeline({"graph": spine, "profiles": profiles, "rates": rates})
```

Inspect `spine(sim)["length"]` before selecting a branch. The example
plans use branch 0. Evaluate `plan(sim)` when it exists. A combined
source (`&`) gives the skeleton, density and velocity in that order.
For arbitrary fields set `input_names`, for example
`FilamentProfile([0, 1], source=spine & temp, input_names=("skeleton", "T"))`
for a deposited temperature calculator `temp`. A standalone named
`Pipeline` also works. Prefer `&` for repeated inputs across branches,
since named outputs are global to a run and can collide if large values
are recomputed. For this grid, `plan.run(sim, cache_small_value_bytes=64_000_000).value`
allows the shared arrays to stay in the per-run cache. Choose the budget
for the available memory. Share the graph across species. Deposit each velocity
with the mass of the **same** selected component. The flux uses the product
of interpolated density and interpolated mass-weighted velocity. It can
differ from direct particle crossings or interpolation of momentum density.
The [moving example](../examples/filaments.py) compares two components
and two apertures at two epochs. For constant mass fractions, adding
component mass rates recovers the rate for the mass-weighted mean flow
on a common surface. Momentum and kinetic energy involve higher moments.
Evaluate them per component before adding their rates.
Use the ordinary result store and study workflow to retain input identities
and parameter choices. See [saved results](database.md).

With a [hydrogen partition](thermochemistry.md) named `split`, use
`hi = split.field("mHI")`. Deposit `ParticleDeposit(bins, hi).filter(gas)`
and `ParticleDeposit(bins, "vel", weight_field=hi).filter(gas)` on the
same grid. Keep the selection on the deposit or its parent pipeline.
A species field already uses its own name in the result. Give a flux
a distinct output key such as `HI_flux` in the pipeline.
A number density cannot replace a particle mass. A zero-weight cell has
an undefined mean velocity. To check additivity on a common flow, use
one velocity field and one geometry for all components. Then the H I,
H II and H₂ budgets sum to total hydrogen on common valid samples. The
neutral reservoir already includes the molecular share.

To restrict the search, pass a boolean `mask` in the input array order.
True includes a cell. For a calculator use `groups = GridClumps([85],
source=mass)`, then `FilamentSkeleton(85, group=1,
source=Pipeline({"grid": mass, "groups": groups}))`. This reuses
`clump_tree(groups_result).mask(1)`. Group IDs start at one. The calculator checks the
stored axis order and physical cell boundaries before using the labels.
Recompute groups after reordering cells or when old labels lack this layout.
For an explicit boolean mask, verify the correspondence yourself.

## Inputs and the meaning of a branch

- **Grids** use named spatial axes and edges. Choose `field` for a scalar
  such as a smoothed tracer. Detection needs uniform spacing along each
  axis. Steps can differ between axes. Field sampling uses the same
  interpolation as `GridSample` and also accepts nonuniform rectilinear
  grids. Irregular points can be deposited first. An independently
  measured network can enter through `filament_graph(vertices, links)`.
- **Maps** can be `ImageData` with physical length units on both axes.
  Pixels use `[y, x]`. The adapter transposes once. A grid follows its
  declared axis order. Graph coordinates always use the increasing subset
  of x, y, z. For a column-density map use mass per area.
- **PPV** contains two position axes and a velocity. Select a channel or
  form a moment map first and retain its physical spatial calibration.
  A spectral channel spacing cannot provide a line-of-sight distance.
  Spatial transport requires three length coordinates and an xyz velocity.
  Supply honest axis metadata. A falsely relabelled cube is undetectable.
- **Boundaries** follow the grid's `periodic` flag. For supplied graphs
  `boxsize` sets one or several periods. Edges use shortest-image
  increments, including across rectangular seams. Subdivide long links
  to disambiguate winding and exact half-period ties. A periodic grid
  needs at least three cells along every axis. A fully filled periodic
  mask has no exterior to thin. Restrict the support first.

`vertices` are indexed by `links`. Each undirected link occurs in exactly
one maximal path through degree-two vertices. Read branch `b` via
`lo, hi = g["branch_ptr"][b:b+2]` and `ids = g["branch_vertices"][lo:hi]`.
`ends`, `length`, `closed` and integer `winding` are per branch. A closed
path repeats its first vertex, while its sampled frame counts it once.
`component` and `degree` are per vertex. Isolated vertices lack a branch.
A positive `min_length` removes short terminal arms simultaneously and
repeats until stable. It removes isolated remnants and retains cycles.

`filament_distance(g, points)` projects onto finite links. It returns arc
length, branch, tangent, the closest image and query-minus-closest
`offset`. Distance queries and matching group links by length. A midpoint
within distance D gives an upper bound on the nearest distance. Within
each group the search extends to D plus the longest half-link, with
allowance for rounding. Matching substitutes the requested tolerance
for D. Candidates from every group compete using exact finite-segment
projections. A tie between branches goes to the
lower ID. Use `to="endpoint"` (degree one), `"junction"` (degree above
two), `"vertex"`, `"node"` (maximum) or `"saddle"` to query a landmark.
A missing target yields index −1 and NaN distance. Supply `critical` with
`"maximum"`, `"saddle"` or `"none"` for externally measured landmarks.
The frame reports the nearest original label in arc coordinates, with
`region` prioritizing saddle and node over junction and endpoint. Other
stations are interior. Use distances for an explicit exclusion radius.

## Choose a definition and test it

The same field can support different, physically useful networks.
[Libeskind et al. (2018)](https://arxiv.org/abs/1705.03021) compare
structure classifiers. A classification of cells, an axis and a network
of critical points answer different questions.

| Method | Operation | Sensitivity and cost |
| --- | --- | --- |
| `geometric` | Threshold a mask and thin simple points with 8/4 or 26/6 foreground/background connectivity. Protect ends. Remove redundant local triangle boundaries while preserving larger cycles. | Depends on threshold, direction order, pixel staircases and the number of erosion layers. A hollow region can retain a sheet. Diagonal contact connects components. |
| `ridge` | At each positive Gaussian scale, compute the physical Hessian by centred differences. Refine a transverse maximum, test the fitted tangent against the voxel, keep the strongest candidate per cell, then thin and connect. | Per-scale smoothing plus batched eigensystems on cells above threshold. Subcell locations depend on field derivatives, bandwidth and the eigengap. Junctions can split. Multiple responses can still create nearby tracks. |
| `persistence` | Descend superlevels. At a merge the older peak survives. Keep peaks whose height above their merge is at least `persistence` and the oldest peak of each component. Extract connecting paths in a spanning forest. | Sorting and basin contacts replace repeated component labelling. Plateaus use flat cell order. Prominence can be stable while paths move. The forest omits loops. A component with one surviving peak gives no connecting branch. |

`threshold` is inclusive on the smoothed physical field. Invalid cells
are excluded. Smoothing divides the filtered observed signal by the
filtered valid mask and reflects open edges. A ridge stencil must have
positive smoothing support at every position. An unobserved neighbour
cannot supply a zero for a derivative. Only `ridge` selects among
multiple scales. For ascending Hessian eigenvalues the weakest normal
eigenvalue is λ(d−1). Require negative normal curvature and a resolved
gap to λd. Maximize −σ²λ(d−1), preferring smaller σ at ties.
`min_response` uses field units. `max_tangent_ratio` bounds
|λd / λ(d−1)|. It can suppress caps and genuine high-curvature regions.
`height` is the smoothed seed value. `scale` and `response` are per vertex.
Start with a Taylor step in the span of the normal eigenvectors. Near a
symmetric face this step alone can overshoot from both sides, leaving a
gap. Keep that subspace fixed and take up to five Newton corrections on a
tensor-product quadratic interpolant of the 3×3 or 3×3×3 stencil.
`refined=True` means that the normal Hessian stayed negative definite,
the iterates stayed within the stencil and the last correction was at
most 10⁻¹¹ grid steps per coordinate. Otherwise test the initial Taylor
estimate and flag it with `refined=False`. Cell ownership uses the fitted
tangent and gives an exact face tie to the cell on the positive side.
Convergence concerns the local interpolant. It cannot certify the
underlying continuous density or establish statistical significance.

A flat direction on the shoulder of an inclined tube can acquire a
small negative second difference. This can add parallel tracks even
when the fitted centre is accurate. For each candidate, project both
Hessians at the seed into the same fine normal plane. Keep smoothing
fixed and double the difference spacing along each axis. With a leading
quadratic truncation term, the correction to the fine estimate H₁ is
D = (H₁ − H₂) / 3. Require H₁ and H₁ + 2D both negative definite within
roundoff. This checks every normal direction throughout the interval
centred on H₁ + D. The estimate is a resolution diagnostic for smooth
fields. It can discard marginal peaks near a split and cannot guarantee
accuracy on coarse or noisy grids. If outer samples are unavailable,
retain the supported fine fit and set `boundary`. The flag includes
two difference steps beyond the Gaussian support.

`pairs` in the persistence result retains positive finite peak, saddle and
elder records before length pruning. `selected` applies only the
prominence cut. Unpaired component maxima have no finite death above
threshold. A saddle label denotes a selected grid merge. This is
zero-dimensional persistence, without higher-dimensional pairings,
separatrix simplification or a sampling significance calibration.

Inspect `boundary` (box or missing cells in the local smoothing and
difference footprint), `undersampled` (0 < σ < largest step) and
`thick` (a remaining complete 2-by-2 grid face). These are warnings.
An unflagged point can still be biased. The graph itself cannot encode
a retained sheet or cavity faithfully. Repeat measurements with different
spacing, thresholds, smoothing, noise realizations and tracer selections.
Compare positions and coverage as well as branch counts.

Extraction works in memory. For thinning, the active-cell neighbour
table with 32-bit indices costs 32 bytes per candidate in 2-D or 104
in 3-D. A nearly full 256³ candidate mask requires 1.625 GiB just for
those indices. Persistence reads neighbours in blocks and keeps the
first contact per basin pair before a final reduction. Its storage
still grows with the grid, active cells and basin contacts. Restrict
the region before deposition if necessary and inspect boundary flags.

## Measure one branch

`filament_frame` unwraps the branch, optionally smooths in arc length and
resamples with a maximum `spacing`. The smoothing sigma is a length.
Uniform arc samples of the residual from the endpoint chord receive
Gaussian smoothing with fixed open ends or periodic winding. This can
shorten the path. Compare `frame["length"]` to the raw branch length.
At a vertex, weight each unit secant by the opposite interval length
and normalize their sum to get the tangent. Project the difference of
the secants divided by the mean interval length into the normal plane.
The magnitude is the reciprocal circumradius for three noncollinear
points. When resampling, rotate both curvature vectors into the station
plane before interpolation. A resolved circular arc thus keeps its
curvature at unequal spacings. The positions and length still follow
the polyline. Curvature at a sharp corner depends on vertex placement.
Open ends have one-sided tangents
and zero estimated curvature. A reversal is singular. The 3-D normal is
transported by minimal rotations, with binormal **t** × **n**. Its starting
azimuth is conventional. Around a closed curve the frame may accumulate
a rotation. In 2-D the normal points left. Station lengths `ds` use half
of each neighbouring arc interval and sum to the measured length.

Reversing a branch preserves its station labels and physical sampling
locations modulo periodic images. A loop retains its starting station.
In 3-D, the normal stays fixed, the tangent and binormal change sign and
angular index j maps to −j modulo the angular count. The two rays swap
in 2-D. This keeps the sampled area comparable even near missing data.

`filament_profile` samples rings about the axis or both sides of a map.
`radii` must start at zero. In 2-D the ordered rays are −**n**, +**n**.
Use `profile[name][i, j]` for a transverse measurement at station `i`
and radius `j`, `axis[name]` for the longitudinal curve and `coverage`
for the fraction of all angular samples retained for each field. Arbitrary
named fields preserve trailing components in physical units. `velocity`
provides axial, radial and, in 3-D, azimuthal components. Radial and
azimuthal velocities at zero radius are undefined. `keep_samples=True`
preserves angular information.

Density adds three distinct measurements.

1. `width` is twice the first radius at half the contrast above the given
   `background`. It requires a central excess and uninterrupted support
   to the crossing. A profile still above half height at the last sample
   has no measured width.
2. `enclosed_line_mass` integrates the piecewise linear density exactly
   against 2πr dr in 3-D or 2 dr on a map. `line_mass` is its last value
   in solar masses per kpc. It includes the background. Incomplete rings
   invalidate subsequent enclosed values. It measures a local section,
   with `folded` warning about neighbouring sections.
3. `branch_density` averages rings by supported arc length, excluding
   folded stations at each radius. Inspect `branch_coverage`. Set
   `floor_window` to minimize the mean of that piecewise linear function
   over a sliding radial interval. Check endpoints and interior extrema
   where both window edges have the same density. Integrals use disjoint
   intervals to keep bright exterior regions out of a faint window.
   `floor_interval` and
   `floor_density` identify the minimum. `floor_radius` is the first
   radius reaching twice that floor from above. The floor requires full
   support over the aperture. This is a **radius**, separate from the
   local full width. It uses interpolated fields. Direct shell counts with
   a chosen particle selection and background window can differ.

## Compare tracers or epochs

```python
from pynbodyext.properties import match_filaments, filament_history

comparison = match_filaments(g, other, tolerance=50, spacing=10)
j = comparison["match"][b]
if j >= 0 and comparison["mutual"][b]:
    counterpart = filament_frame(other, int(j), reverse=bool(comparison["reversed"][b]))
history = filament_history({98: earlier, 99: g}, reference=99, branch=b,
                           tolerance=50, policy="unique")
```

Here `other` is a second tracer and `earlier` is an earlier measurement
in the registered frame. For each link, subdivide to at most `spacing`
(default half the tolerance). Project subdivision midpoints onto candidate
branches. Each probe contributes its arc weight once per candidate.
At a bend, ties within roundoff use the first segment in traversal order,
as in `filament_distance`. The tangent at that corner is conventional.
A branch with all probes inside tolerance has exact unit coverage.
Partial coverage uses arc weights because subdivisions can differ in
length. `coverage` records both fractions. `alignment` is the
mean absolute tangent cosine. Both fractions and alignment must pass
their cuts (defaults 0.5). Among eligible pairs maximize the lesser
coverage, then minimize mean separation, then choose the lower index.
`mutual` requires reciprocal first choices. `offset` is mean target minus
reference. Curved offsets can cancel. Inspect the scalar `distance` too.
Refine the pitch near a hard distance cut. Matching groups probes to
target 65,536 candidate projections at a time, allowing a larger group
when a single probe has more neighbours. Memory also depends on the
number of distinct branch pairs.

Set `landmark_tolerance` to further require two terminal maxima and a
single interior saddle, checking both endpoint orderings and minimizing
the larger endpoint distance. All three distances must pass. See
`node_distance` and `saddle_distance`. Unlabelled or more complex
branches fail this extra cut. Default matching uses the signed tangent
cosine for reversal. With landmarks the endpoint ordering sets the sign.
A tangential crossing or a projected overlap can still confuse an
association. Use `pairs` and `candidate_count` to inspect possible splits.

`filament_history(table, "spines", reference=99, tolerance=50)` also
accepts a study with a branch timeline. Each comparison starts from the
same reference. The default `unique` requires a single eligible match on
both sides. `mutual` permits alternatives and `best` accepts one-sided
first choices. Gaps, ambiguity and failure reasons remain explicit with
the original saved references. No branch ID is stable across snapshots.
A positional match gives neither a material trajectory nor a surface
velocity. Choose a common physical scale and register every frame first.

## Integrate oriented transport

Choose a 3-D branch, physical radius R, `spacing`, `smoothing` and an
angular origin for momentum via `center`. On a disk the normal is the
ordered tangent **t**, the area is πR² and radial nodes are midpoints in
r². The lateral unit normal **e** points outwards. With curvature vector
**κ**, the area of one angular strip is

$$
dA = R (1-R\,\boldsymbol{\kappa}\cdot\mathbf{e})\,ds\,d\theta .
$$

At R|**κ**| ≥ 1 the side can fold. Use
`R * (curvature + curvature_roundoff) >= 1 - sqrt(eps)` for both
side rates and branch profile support. The dimensionless term is about
1.5 × 10⁻⁸. The other term is a first-order estimate in inverse kpc.
For each vertex use machine epsilon times its distance from the origin
as the coordinate precision. Add the two endpoint errors for each edge.
For incident lengths a and b, edge errors u and v and spanning chord c,
propagate the turn and chord errors as
`(2 * (u/a + v/b) + curvature * (u + v)) / c`. Interpolate this estimate
along the branch. It can grow quickly for finely spaced vertices far
from the origin. Recenter before constructing the graph when possible.
The estimate excludes measurement noise and discretization bias.
Report the nominal area of a folded strip with zero owned area and no
rate. Disks remain local measurements. `independent`
uses every eligible sample. `overlap="nearest"` keeps a sample only for
the nearest **raw branch**, even if the measuring frame was smoothed.
Ties go to the lowest branch ID. This partitions interbranch overlaps at
sample locations. It does not clip self-intersections, conserve a volume
through a junction or remove nonlocal collisions between distant bends.
Keep R below half the shortest periodic side.

For surface velocity **u**, flow **v**, outward or axial normal **n** and
density ρ, the signed mass contribution is
$d\dot M=\rho[(\mathbf v-\mathbf u)\cdot\mathbf n]\,dA$.
`surface_velocity` defaults to zero. Supply an xyz constant, a grid, or
one xyz vector per **ordered** station. Reorder station velocities when
reversing the path. Only the normal crossing uses the relative velocity.
The same advection law as `surface_transport` supplies mass, kinetic and
angular momentum contributions. Advected linear momentum uses **v**,
angular momentum uses (**x** − **center**) × **v** in unwrapped
coordinates, and `spin` uses the moment about the local station projected
onto **t**. Pressure, magnetic stresses and gravitational torque are outside
this advective budget. `magnetic_alignment` is the area-weighted mean
absolute cosine to the axis. Zero field has no direction.

To compare with `angular_momentum_flux` in a translating frame of velocity
**w**, keep the same angular origin at the measurement time. Pass **v** − **w**
and **u** − **w** to `filament_transport`. Even a surface at rest in the input
coordinates moves at −**w** in that frame. The crossing rate stays fixed
while the carried angular momentum changes. The mesh result retains the
origin in `angular_momentum["center"]`. An individual station cannot
supply a closed control volume for a time budget.

In a periodic domain the first vertex anchors the unwrapped coordinates.
Reversing an open path across a seam can shift the whole curve by a
box vector. On a winding loop the first station stays fixed and only the
other stations shift by `-winding * boxsize`. Compare corresponding
stations in the same image. For a fixed origin, translating a station
by **a** adds **a** × its momentum rate to its angular momentum rate.
Translating just the origin by **a** subtracts the same term. Apply
the axial sign change separately when comparing opposite traversals.

- `disk` and `side` contain one value per station. `mass["inflow"]` is
  negative, `outflow` positive and `net` their signed sum in solar masses
  per year. Vector partitions use the mass crossing sign. Positive axial
  rate follows **t**. Negative lateral rate means accretion.
- Compare disks along the branch. **Never sum consecutive disk rates.**
  For a non-overlapping open tube with complete coverage, net outward
  rate is last disk minus first disk plus the sum of lateral strips.
  A closed loop has no end caps. Reversing the path changes the axial
  sign and leaves the lateral outward convention unchanged.
- `area`, `owned_area` and each budget's `valid_area` distinguish geometry,
  ownership and actual support. Coverage divides valid area by full
  area. Partial rates use only supported samples without renormalization.
  No support gives NaN. Inspect `keep_samples=True` before attributing
  a change to physical accretion. Refine the grid, disk quadrature and
  longitudinal spacing separately.

Profile and transport calculations each construct one frame for the
branch and sample successive groups of whole stations. Each group targets
32,768 quadrature nodes or one station if it is larger. Keeping all
samples still costs memory proportional to station count times
`(radial_bins + 1) * azimuths` for transport or `len(radii) * azimuths`
for spatial profiles in 3-D. When opposing flows nearly cancel,
compare the residual with the unsigned throughput and the change under
refinement. A relative error computed against a near-zero net is unstable.

## Numerical checks and limits of interpretation

The [example](../examples/filaments.py) recovers a 0.500 kpc tracer
offset. With background 1, a Gaussian excess of dispersion 1 kpc has
analytic full width 2.355 kpc and measured width 2.351 kpc. The inclined
control probes 101 true positions within ±6 kpc of the centre. It uses
scales 0.75, 1 and 1.4 kpc with threshold and response cut 0.15.

| Cells per side | Median error, clean (kpc) | Median error, additive noise σ = 0.1 (kpc) |
| ---: | ---: | ---: |
| 32 | 0.0028 | 0.0365 |
| 64 | 0.0004 | 0.0128 |
| 96 | 0.0001 | 0.0045 |

These are point-to-network distances for one fixed seed. They do not
penalize extra branches or measure completeness. The [numerical tests](../tests/test_filament_numerics.py)
also count superlevel components at every unique value and compare
periodic projections to exhaustive images. The [section tests](../tests/test_filament_support.py)
check a moving cylinder against the integrated divergence, among other controls.

Two equal parallel Gaussian tubes of dispersion 1 kpc smoothed by a
Gaussian of dispersion 0.75 kpc have transverse dispersion 1.25 kpc.
The second derivative at the midpoint changes sign at separation 2.5 kpc.
With threshold 0.15 for unit input amplitudes, a 20 kpc transverse box
and 64 cells across, the tests recover one ridge at separation 2 kpc
and two at 3 kpc. At separation 2.6 kpc on a 32-cell grid, a transverse
shift of 0.2 cells changes the count from zero to two. The curvature
test can reject a marginal central track. At 64 cells both phases yield
two. In a separate 432-case translation and
inclination check (24³ and 32³, six directions, 36 offsets), the largest
central probe distance was 0.011 cell, rounded up. A single Taylor step
alone missed the axis by over 0.25 cell or gave no path in 122 cases.

Also check the reverse distance. We sampled a Gaussian tube of dispersion
1.15 kpc on a 48³ grid spanning 16 kpc, with eight directions and three
phases, smoothing 0.7 kpc and a cut at 0.34 of the original peak. With
only fine differences, the largest distance from a central axis probe to
the graph was 0.00164 kpc or less. Yet 210 of 891 interior vertices lay
over 1 kpc from the true line. With the extra curvature check, the most
distant of 681 interior vertices lay within 0.00178 kpc, and all four
interior forks disappeared. Doubling the last cell width left one outlier
among 603 vertices. At eight times that width relative to the finest grid,
all ridge vertices touched the boundary stencil. The median of the 24
median probe distances rose to 0.58 kpc. These figures describe this
control, with no response or tangential curvature cut.

For geometric thinning, 512 exhaustive binary 3-by-3 masks, 600 random
2-D and 3-D masks, a solid torus and a spherical shell reproduced component
and independent cycle counts derived from the input cubical cells.
These counts concern open masks before terminal pruning. A graph cannot
store the shell's enclosed volume. For periodic domains we also checked
511 non-full 3-by-3 masks and 700 random masks with side lengths from
3 to 11. Component and cycle counts agreed with the ranks of the cellular
boundary maps after identifying opposite faces.

A local zoom region at output 99 contained 1,457,592 gas samples and
2,748,550 dark matter particles in an open cube 1,276.58 physical kpc
across, centred on the catalogued group centre. Deposit mass with linear
assignment and velocity with mass weights. Use gas density threshold
85 solar masses per cubic kpc, smoothing σ = 38 kpc and terminal length
cut 1.2σ. For ridges use 0.65σ, σ, 1.4σ, response cut 5% of threshold and
tangent ratio at most 0.5. For persistence require 40% of the threshold
in prominence. Entries are **branch count / total kpc / seconds**.
Times are local medians of three extractions per field in rotating order,
excluding deposition and input. Machine load affects these timings.

| Grid | Geometric | Ridge | Persistence |
| --- | ---: | ---: | ---: |
| 64³ | 56 / 10,142 / 0.10 | 111 / 11,870 / 0.29 | 1 / 1,431 / 0.07 |
| 96³ | 88 / 13,022 / 0.29 | 129 / 11,935 / 0.86 | 1 / 1,454 / 0.23 |
| 128³ | 123 / 15,600 / 0.76 | 172 / 12,768 / 2.43 | 1 / 1,452 / 0.66 |

At 64³, 505 of 508 ridge vertices passed local refinement, 145 had a
boundary flag and eight lay within complete grid faces. Flags can overlap.
Re-extracting on the integrated 2-D
gas map with threshold 80,000 solar masses per square kpc produced five
ridges at 64² and seven at 128². The calibrated image and grid paths
agreed. The map loses depth, so its topology changes.

### How many branches match?

For the 111 gas ridges at 64³, use 50 kpc tolerance and default matching
cuts. As an orientation control, rotate each target graph about the
group centre through the 23 nonidentity proper rotations of the cube.
These preserve branch geometry and radial distances. The range is a
sensitivity diagnostic. It does not calibrate a false discovery rate.

| Target | Reciprocal | Unique in both directions | Reciprocal after rotation |
| --- | ---: | ---: | ---: |
| Gas, 96³ | 72 | 43 | 3–11 |
| Gas, output 98, 64³ | 79 | 45 | 3–9 |
| Dark matter, density threshold 500, 64³ | 15 | 7 | 4–12 |

Increasing the tolerance to 100 kpc gave 30 reciprocal gas to dark
matter matches, within the rotated range of 11–30. Check ambiguity
before interpreting an increase in matches.

For nine outputs from redshift 2.32 to 0, centre on the first group
in each catalogue, retain the coordinate axes and compare to output 99.
Use a cube six times the current group radius `R200c` across, where the
mean enclosed density at this radius is 200 times the critical density.
With fixed physical cuts, output 90 had 18 reciprocal and 13 unique matches.
For a second convention, multiply the reference box size, smoothing,
pruning length and tolerance by the scale factor ratio a/a₉₉, and the
density and response cuts by (a/a₉₉)⁻³. The reciprocal counts at
outputs 90 and 98 became 26 and 69. Changing registration, resolution
and thresholds together prevents attribution to a single cause.
These matches alone cannot establish ancestry.

Ten Poisson reweightings of gas elements at 64³ produced 52–64 geometric
branches, 98–134 ridge branches and one persistence connection. Of the
original 111 ridge branches, 60–76 had reciprocal counterparts per trial.
Correlated elements make this a sensitivity check. Holding the other
cuts fixed and raising the density threshold by 10% shortened the one
persistence path from 1,431 to 968 kpc.

### How stable are the rates?

For the longest reciprocally matched gas branch at 64³, path smoothing
25 kpc reduced 531.0 kpc to 465.7 kpc. Fix that geometry, spacing 10 kpc,
radius 20 kpc and an unmoving surface in the frame of the inner dark
matter. Using 8 radial bins and 32 azimuths gave median axial rate
+0.017859 and integrated lateral rate −0.016734 solar masses per year
with full coverage. At 32 bins and 128 azimuths the latter became −0.016726.
Keeping that quadrature and changing the field to 128³ gave −0.023835.
At the original angular and radial sampling, changing station spacing
from 10 to 1.25 kpc changed the 64³ lateral rate from −0.016734 to
−0.016877. Increasing the path smoothing from 15 to 45 kpc at 10 kpc
spacing changed it from −0.013258 to −0.019861. The field and the path
therefore matter even when the quadrature appears stable.

For a particle check at each of the same 48 disks, centre the positions
on the station and rotate both positions and velocities so the tangent
becomes +z. Take a cylinder
with radius 20 kpc and half-depth h on either side. The two outputs of
`PlanarTransport([0, h])(selection)["mass_flux_by_side"]`
use opposing outward normals. With one phase, the signed mean across the
full depth is $(F_{+z} - F_{-z})/2$. This equals the sum of particle mass times axial velocity
divided by 2h, excluding particles exactly in the midplane. Full depths
10, 20 and 40 kpc gave median gas rates +0.01751, +0.01817 and +0.01860
solar masses per year. Two of the 48 thinnest dark matter slabs were
empty. At 128³, minimum grid coverage for dark matter on these disks
fell to 8.2%. On the fully covered 64³ gas grid, interpolating momentum
density directly gave a lateral rate of −0.01723. Compare support,
slab thickness and interpolation order before interpreting differences.

Nearest-branch ownership retained 95.8% of the full lateral area at
the original settings. Some stations lost all their support. Do not
treat those missing rates as zero. In the second region, even independent
sections had mean lateral coverage of only 0.913 at 20 kpc and 64³.
A separate check sampled metallicity, temperature of non-star-forming
gas and mass-weighted magnetic vectors at three outputs. Independent
area sums agreed with the disk and lateral alignment measurements.
Reversing and rescaling the field left the absolute cosines unchanged.
These examples test numerical sensitivity and conventions. They do not
establish a population trend.

## Method choices in the literature

- [Koch & Rosolowsky (2015)](https://doi.org/10.1093/mnras/stv1521)
  motivate mask skeletons and pruning. [Bertrand & Malandain (1994)](https://doi.org/10.1016/0167-8655%2894%2990046-9)
  describe simple points. A length cut alone cannot account for brightness
  contrast, the beam or the reliability of a terminal feature.
- [Pogosyan et al. (2009)](https://arxiv.org/abs/0811.1530),
  [Cautun et al. (2013)](https://arxiv.org/abs/1209.2043) and
  [Pfeifer et al. (2022)](https://arxiv.org/abs/2201.04624) illustrate
  local derivative conditions, multiscale classification and the step
  from a classified field to a skeleton. The local quadratic estimator
  uses a line localization principle discussed by [Steger (1998)](https://doi.org/10.1109/34.659930).
- [Chen et al. (2015)](https://arxiv.org/abs/1501.05303) use iterative
  subspace-constrained mean shift. It is attractive for a point sample
  but requires a bandwidth, iteration control and a separate rule for
  constructing links. [Bonnaire et al. (2022)](https://arxiv.org/abs/2106.09035)
  regularize a principal graph. The imposed graph prior can affect
  connectivity and the fitted branches. Neither is run by `ridge`.
- [Sousbie (2011)](https://arxiv.org/abs/1009.4015) describes a fuller
  topological construction. The component filtration here preserves
  merge heights on the chosen grid. It cannot recover the full critical
  complex or distinguish sampling noise by itself.
- [Dhawalikar & Paranjape (2024)](https://arxiv.org/abs/2402.18669),
  [Yang et al. (2025)](https://arxiv.org/abs/2507.02476) and
  [Shen et al. (2026), sections 2.3–2.4](https://doi.org/10.1093/mnras/stag2468)
  motivate explicit curvature, local width, background and landmark
  controls. Here the optional landmark cut supplements arc coverage.
  The background is evaluated on an interpolated grid with a continuous
  sliding window. Record these differences before comparing catalogues.
- [Wells et al. (2025)](https://arxiv.org/abs/2510.05101),
  [Arroyo-Chávez et al. (2026)](https://arxiv.org/abs/2603.06990) and
  [Pasté et al. (2026)](https://arxiv.org/abs/2604.24852) motivate
  distinguishing projected gradients, longitudinal flow, angular momentum
  and anisotropic inflow. [Wallace et al. (2026)](https://arxiv.org/abs/2612.13824)
  examine evolution and sampling volume. [Oers et al. (2026)](https://arxiv.org/abs/2606.04713)
  study projected magnetic orientations. A three-dimensional mean of
  absolute cosines has a different projection and weighting convention. Record the tracer, selection,
  scale, reference epoch and ambiguity policy with each comparison.
