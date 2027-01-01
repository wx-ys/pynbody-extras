# Six-dimensional phase-space density and mixing

[简体中文](phase_space.zh-CN.md) · [Measurements](../pynbodyext/properties/README.md) · [Example](../examples/phase_space.py) · [Design](adr/0074-phase-space.md)

Two velocity streams can pass through the same position with a low density
between them in velocity space. Measure the mass per $d^3x\,d^3v$ to resolve
that gap. Spatial density and $\rho/\sigma^3$ alone lose this information.
The estimate is coarse-grained at the reported local resolution.

## Measure one population

Start with a selection called `stars`. Supply physical or convertible `pos`,
`vel` and positive `mass`. Remove wind particles, unwrap any periodic boundary
and choose a velocity convention first. Use physical kpc and km/s consistently
across epochs. A cut through a stream removes possible neighbours.

```python
import numpy as np
from pynbodyext.properties import PhaseSpaceDensity

field = PhaseSpaceDensity()(stars)
print(field.f.units, field.valid.mean())
print(np.nanmedian(field.neff), np.nanmedian(field.support_volume))
grid = np.r_[0, np.geomspace(1e-5, 1e4, 91)]
curve = field.distribution(grid)
print(curve.excess_mass, curve.unresolved_mass)
print(curve.max_volume_fraction[0])
```

Each `f` has units $M_\odot\,\mathrm{kpc}^{-3}(\mathrm{km/s})^{-3}$.
The order matches `stars`. The grid is illustrative. For a first look
`field.distribution()` uses zero and a logarithmic grid spanning that sample.
Fix one physical grid before comparing populations.

To share one calculation and retain both products in a store, bind the
reduction to the same density calculator.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import PhaseSpaceDistribution

density = PhaseSpaceDensity(k=32, workers=4)
tails = PhaseSpaceDistribution(grid, source=density)
plan = Pipeline({"particles": density, "curve": tails})
result = plan.run(stars)
assert result.value["curve"].excess_mass.shape == grid.shape
```

For arrays, use `phase_space_density(x, v, mass)` with shapes (N, 3),
(N, 3) and (N,). Bare numbers mean kpc, km/s and solar masses. Evaluate
independent probes in the same frame with a pair of (Q, 3) arrays.

```python
from pynbodyext.properties import phase_space_density

x, v, m = stars["pos"], stars["vel"], stars["mass"]
probe = phase_space_density(x, v, m, query=(x[:10], v[:10]), batch_size=512)
assert probe.mass is None
```

Every source is eligible for an independent probe, even at the exact same
coordinates. Omit `query` for particle estimates that exclude their own
row. A probe has no assigned particle mass or volume element to integrate.

## Choose and check the resolution

| Setting | Meaning |
| --- | --- |
| `metric="adaptive"` | Regularized local covariance, including position–velocity correlations and tilted velocity ellipsoids. |
| `metric="block"` | Local position and velocity scales, with spherical symmetry within each three-dimensional block. |
| `metric="global"` | One RMS scale for each block, re-estimated for every input sample. |
| `metric=(2, 120)` | Fixed scales of 2 kpc and 120 km/s, also accepted as unit-bearing quantities. The bandwidth still adapts. |
| `k=32` | Rank of the neighbour defining the support. Try 16 and 64 as resolution controls. |
| `leaf_size=256` | Target upper count of a group sharing a local metric. Repeated coordinates can stop splitting earlier. |
| `batch_size=4096, workers=1` | Upper bound on simultaneous queries and requested CPU workers. |

The adaptive partition compares three-dimensional count entropies in
position and velocity. Bisect the widest coordinate in the lower-entropy
block near its median. At a leaf, compute the covariance $C$ and a matrix
$B$ with each block's mean variance on its three diagonal entries.
The adaptive covariance is $0.95C+0.05B$. The block choice uses $B$.
An exactly collapsed local block uses its global scale for regularization.
Particle counts set the geometry. Individual masses enter the kernel sum.

The search extends across all leaves. The optional native path reuses
one tree across metrics. The array path searches the full transformed
sample for each active metric and can be slower on large inputs.
Neither path forms a full pairwise distance matrix. The search and the
output order are independent of the worker count.

Let $L$ map whitened coordinates back to physical units and $h$ be the
distance to the kth neighbour in whitened coordinates. Then

$$
V_h=\frac{\pi^3}{6}h^6|\det L|,\qquad
f=\frac{\sum_{r_i<h} w_i}{V_h},\qquad
N_{\rm eff}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}.
$$

Use $w_i=4m_i(1-r_i^2/h^2)$ for the default quadratic kernel or $w_i=m_i$
for `kernel="tophat"`. The boundary has zero weight for both. With distinct
distances there are k−1 interior neighbours. Ties and unequal masses can
reduce the effective count further. `support_volume` is $V_h$. The
`position_width` and `velocity_width` are RMS projected half-widths.
`axis_ratio` reports anisotropy after removing the two local block scales.

At least k+1 particles are needed on the sample and k sources for independent
probes. Zero bandwidth, zero interior weight and an absent empirical scale
give NaN densities. Inspect `valid` before reducing. A fixed metric allows
smoothing even a cold sheet, but the transverse resolution then affects the
answer. There is no boundary-volume correction. Test aperture, orientation,
metric and resolution sensitivity before interpreting the high-density tail.

## Read the distribution

Each resolved particle represents a phase volume $m_i/f_i$. For a threshold
$f_0$, `mass_above`, `volume_above` and `count_above` use $f_i>f_0$.
The mass and volume in $(t_j,t_{j+1}]$ are `bin_mass[j]` and `bin_volume[j]`.
Divide by $\Delta\log_{10}f$ for densities per dex, excluding the interval
starting at zero. The excess mass is

$$
D(f_0)=\sum_{f_i>f_0} m_i\left(1-\frac{f_0}{f_i}\right).
$$

It has mass units, equals the resolved mass at zero, is decreasing and convex
in threshold, and vanishes at the highest measured density. The calculation
accumulates nonnegative contributions from high to low thresholds. This keeps
a small high-density tail visible even when lower-density particles dominate
the mass. Use `phase_space_distribution(f, mass, grid)` for existing arrays.
A missing density contributes only to `unresolved_mass`.

An isolated particle can have a very small $f_i$ and dominate the volume.
For each threshold, `max_volume_fraction` gives the largest single
$m_i/f_i$ divided by `volume_above`, or NaN for an empty tail. Compare
this share with `count_above` and check the low-density cutoff. This
occupied volume differs from the search volume `support_volume`. A well
populated kernel can still span a vast region. Neither diagnostic removes
particles. The same share is available for each epoch of a mixing history.

For a measured field, changing just one $f_i$ can move the sample maximum
arbitrarily, while it changes $D(f_0)$ by at most $m_i$ at any threshold.
This bound assumes the other estimates are held fixed. Changing a source
particle and refitting can affect many nearby estimates.

## Follow the same IDs

Use the same `ParticleSample` at each epoch. Query a wide enough region to
retain escapers. For stars, include the later IDs if new births matter.
In this example `early` and `late` are stellar selections with unique IDs
and a dimensionless formation scale factor `aform`. The earlier epoch has
scale factor 0.6 and the later one 1.0.

```python
from pynbodyext.properties import ParticleSample, PhaseSpaceMixing

ids = sorted(set(map(int, early["iord"])) | set(map(int, late["iord"])))
sample = ParticleSample(ids, fields={"mass": "Msol", "aform": "1"})
mix = PhaseSpaceMixing({10: sample(early), 20: sample(late)})
old = mix.measure(grid, formed=(0, 0.6), mass_reference=10)
young = mix.measure(grid, formed=(0.6, 1), membership="available")
print(old.present.sum(axis=1), old.used.sum(axis=1), old.reasons)
print(old.current_mass, old.tracer_mass, old.median_neff)
if all(reason is None for reason in old.reasons):
    delta = old.change(10, 20, normalized=True)
    print(delta.min(), delta.max())
```

The integer set union preserves large IDs even if one frame has signed
integers and the other has unsigned integers.
The formation interval is open on the left and closed on the right.
All observations of the same ID must agree on membership, even when the
dates are within the tolerance for a constant field. When the sample records
a float32 scale, round the cut in the original field unit. For older promoted
samples with no precision record, resample to recover this information.
Use `formation_field="tform"` with a sampled time and, for example,
`formed=("0 Gyr", "4 Gyr")`. An ID absent from an aperture can have entered
later from elsewhere. Inferring formation requires a formation measurement.

For a stored main branch, run `tree.study(calculations={"stars": sample})`.
After running or reloading the table, call `PhaseSpaceMixing(table, "stars")`.
A `particle_trajectories(...)` result also works. Snapshot order,
missing reasons and pinned references are retained. Explicit `None` values
in a snapshot mapping record gaps. No missing values are interpolated.

- `membership="common"` fits the IDs present in every observed frame.
  Track losses in `present` and inspect `used` for the actual intersection.
  The intersection can favour survivors. Supply a wider source to recover
  the original cohort.
- `membership="available"` fits the observed members at each epoch. Changing
  populations, including newborn stars, can grow their own high-density tail.
- `mass_reference=10` freezes each particle's weight in both the density
  estimate and the integral. By default both use current masses. The history
  retains both totals. `fraction` is D divided by the tracer mass at each epoch.
- A missing, empty, undersampled or partly unresolved epoch has a NaN curve.
  `change(before, after)` requires two measured endpoints and returns later
  minus earlier in mass units. Use `normalized=True` for differences in D/M.

## Connect to bar and tidal diagnostics

Measure dark matter on a separate sample with `fields={"mass": "Msol"}`.
For tidal remnants, select IDs from independently established progenitor
membership and track them across a wider region. A stellar orbit sample
requires independent [orbital checks](orbits.md). For two repeated frequency
maps with identical tracer order, inspect agreement and possible line changes
before retaining candidate IDs.

```python
# first_map and repeat_map refer to the same tracers and rotating axes.
stable = first_map.compare(repeat_map, tolerance=0.01)
tags = np.asarray(tracer_ids)[stable["family"] == "x1-related"]
tagged = mix.measure(grid, ids=tags, mass_reference=10)
print(tagged.used.sum(axis=1), tagged.reasons)
```

`mix.measure` refits the tagged population alone. A sparse orbit subsample
represents only its sampled mass. To measure its contribution to the field
of all `stars` at one epoch, keep the original density estimates and match
the tags to that field's rows.

```python
from pynbodyext.util.arrays import match_ids

indices, found = match_ids(stars["iord"], tags)
if len(found) != len(tags):
    raise ValueError("Expand the selection to cover all tagged IDs.")
ambient = field.distribution(grid, rows=indices)
```

Here each term uses the ambient density and the tagged particle's own mass.
Only contributions from disjoint sets on the same field add linearly.
Repeat with the same mass convention, IDs and density grid at later epochs.

High f alone cannot establish orbit trapping. The mixing interpretation of
D requires a suitable coarse-graining and a closed collisionless population.
Sampling error, selection, star formation and evolving resolution can change
an observed curve in either direction. Compare several k values and metric
choices before drawing a physical conclusion. The [standalone example](../examples/phase_space.py)
checks a known dilation and includes a newly formed population.

## Test for a change caused by smoothing

Take one snapshot and drift its particles freely for a short time, keeping
their velocities, membership and masses fixed. The map
$x'=x+v\Delta t$, $v'=v$ is reversible and has unit Jacobian. It preserves
the exact continuous D at every threshold. A fresh estimate can change
because the neighbours, partition and smoothing ellipsoids change.

```python
from pynbody.units import Unit

x = np.asarray(stars["pos"].in_units("kpc"), dtype=float)
v = np.asarray(stars["vel"].in_units("km s^-1"), dtype=float)
m = stars["mass"].in_units("Msol")
scale = Unit("km s^-1 Myr").ratio("kpc")
fractions = {}
for dt in (0, -5, 5):
    trial = phase_space_density(x + (dt * scale) * v, v, m, k=32)
    if not trial.valid.all():
        raise ValueError("Unresolved drift control")
    tail = trial.distribution(grid)
    fractions[dt] = np.asarray(tail.excess_mass / tail.resolved_mass)
print(fractions[5] - fractions[0], fractions[-5] - fractions[0])
```

Both trials start at the original positions. Keep particles that drift
outside the initial aperture. Choose the time in Myr to give a relevant
displacement, and repeat for several metrics and k values. If even this
reversible control gives a comparable shift, a measured decline by itself
is weak evidence for mixing. The control probes sensitivity to a specific
deformation. Do not subtract it as a bias correction or treat it as a
confidence interval.

## Method references

[Ascasibar & Binney (2005)](https://arxiv.org/abs/astro-ph/0409233) discuss
binary partitions. [Sharma & Steinmetz (2006)](https://arxiv.org/abs/astro-ph/0507550)
motivate entropy selection and anisotropic kernels. [Maciejewski et al. (2009)](https://arxiv.org/abs/0810.0504)
compare local metrics. [Dehnen (2005), §6 and equation 41](https://arxiv.org/abs/astro-ph/0504246)
gives the particle estimator and discusses resolution limitations.
