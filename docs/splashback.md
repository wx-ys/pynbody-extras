# Halo density steepening and first apocentres

[简体中文](splashback.zh-CN.md) · [Runnable example](../examples/splashback.py) ·
[Design and references](adr/0076-halo-boundaries.md) · [Particle histories](gas_and_histories.md)

Run `uv run --no-sync python examples/splashback.py` from the repository root.
It recovers an inner truncation at 110 kpc and a total slope minimum near
204 kpc. A separate set of 144 eccentric orbits gives a first-apocentre
75th percentile near 17 kpc.

For a spherical overdensity boundary, use `VirialRadius(overdensity=200,
rho_def="critical")` on a centred sample. The search extends to twice the
largest particle radius. Check coverage before interpreting an exterior
root. If several shells solve the density equation, inspect the reported
radii and explicitly request `root="inner"` or `root="outer"`. The recipe
records this choice. Report it separately from the three measurements below.
See [ADR-103](adr/0103-catalogue-and-history-boundaries.md).

| Question | Input | Measurement |
| --- | --- | --- |
| Where does the selected density decline fastest? | Complete spherical shells at one epoch | `density_steepening(...).radius`, $R_{\rm steep}=\arg\min d\ln\rho/d\ln r$ |
| Where does the fitted inner component truncate? | A constrained two-component fit | `r_trunc`, the model parameter $r_t$ |
| Where do infalling particles first turn back after pericentre? | Resolved trajectories spanning infall and return | `splashback_radius(...).radius`, $R_{\rm sp,p}$ at a stated epoch and percentile $p$ |

These three lengths can all differ. No universal conversion is assumed.
An estimate with `status != "ok"` has no reported minimum or event radius.
Read the warnings even when the status is successful.

## One output

Start with a halo-centred region extending well past the expected feature.
Use particles around the halo, including material outside any membership
catalogue. For periodic positions subtract the centre, then wrap the offsets
into the central image with `ShiftPosTo(center).then(WrapBox(boxsize=L, convention="center"))`.
Use the [frame operations](../pynbodyext/transforms/README.md) once. For
raw periodic snapshots, `Pipeline({"slope": plan}).transform(frame)(sim)`
owns the transform and restores the original positions. For a direct frame
call, keep its handle and call `handle.revert()` in a `finally` block. Check that
the outermost complete sphere fits inside half the period and any cutout.
A shell volume check cannot detect missing solid angle or missing particle
families. Use a consistent species selection and examine low-resolution mass
fractions in mixed-resolution regions.

```python
from pynbodyext.calculate import Bin1D

def density_boundaries(sim, edges, r200m, complete, rho_background):
    shells = Bin1D("r", edges=edges)
    limits = {"search_kpc": (0.7 * r200m, 2.35 * r200m),
              "coverage_kpc": (0, complete), "resamples": 256, "seed": 7}
    profile = shells(sim.dm).profile.select("mass.density", "mass.disp", "count", "measure")
    local = profile.post.density_steepening(window=13, **limits)
    fitted = profile.post.density_steepening(method="truncated", background=rho_background, **limits)
    return local, fitted
```

Here `edges` use the units of `sim["r"]`. For example, with positions in
physical kpc, try `np.geomspace(0.15, 4, 73) * r200m`. The search and
coverage limits always use physical kpc. Supply the mean background of
the selected matter in $M_\odot\,{\rm kpc}^{-3}$ at this epoch. Zero is
the default. For a batch of fits, measure the four columns once and call
`profile.post.density_steepening(...)` on them with different settings.
The profile retains its unit conversion context. `local.settings` saves
the resolved arguments for `profile.post.density_steepening(**local.settings)`.
For a single live measurement, build `shells.profile.post.density_steepening(**limits)`
and apply `.filter(FamilyFilter("dm"))` before running it.

- `local` fits a cubic to log density against log geometric radius in each
  contiguous odd window. On unequal log widths it first estimates a power
  law from the two end shells and corrects for spherical volume averaging
  within each shell. This removes a bias for a pure power law. Curvature
  within wide shells can still move a feature. A quadratic refines an
  interior derivative minimum. The default window is nine shells.
  Allow half a window of extra data at each end of the search. Repeat
  across bin counts and widths.
- `truncated` fits the whole continuous supported run containing the search
  window. Set `coverage_kpc` or choose the grid to control the fitted range.
  The model follows [Diemer (2023), equations 9–10](https://arxiv.org/abs/2205.03420)
  with a finite-range outer approximation.

$$
\rho(r) = \rho_s \exp\left[
-\frac{2}{\alpha}\left((r/r_s)^\alpha-1\right)
-\frac{(r/r_t)^\beta-(r_s/r_t)^\beta}{\beta}\right]
+A(r/r_p)^{-s}+\rho_{\rm bg}.
$$

The fit holds $\alpha=0.18$, $\beta=3$ and the background fixed unless
specified. The pivot $r_p$ is the geometric mean of the fit limits.
It integrates over shell volumes, fits robust log residuals with a 0.1
log-density noise floor and differentiates the continuous **sum**. Inspect
`parameters`, `model_density` and `rms_log_density`. An unconstrained fit
suppresses $r_t$. A constrained fit may yield $r_t$ even without a minimum.

Supported shells have positive inner radius and density and at least
`min_effective` (default 10) effective particles,
$N_{\rm eff}=(\sum m)^2/\sum m^2$. Inspect `mask`, `log_slope` and
`candidate_radii`. A gap, an edge minimum or a recovery below `min_depth`
(default 0.1 in slope on either side) can prevent a detection.
`multiple_minima` flags competing features. The local method needs
`window + 2` supported shells or more, the fit at least nine.

For `resamples` of at least two, independent gamma multipliers with mean
one and variance $1/N_{\rm eff}$ perturb each shell. Each draw repeats the
search or refits the model from the fitted solution. `interval` and
`truncation_interval` give conditional 16th–84th percentiles. Each needs
a measured value and at least two successful draws covering at least half
the trials. Inspect `resample_success` for minima and `truncation_success`
for constrained refits. The latter includes fits without a slope detection.
These intervals omit correlations between shells, centring, substructure,
background and method choices.

## Several outputs

Track one stable ID population from outside the evolving aperture, usually
$R_{\rm 200m}$, through at least two outputs after the putative apocentre.
Select a region wide enough at **every** epoch. Restricting the sample to
the final halo can preferentially lose large apocentres. A missing early
particle or a membership cut can censor an entire subsequent first orbit.
Avoid stitching a trajectory across a halo identity change.

```python
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParticleSample, particle_trajectories, splashback_events

def measure_passages(outputs, ids, ages, centers, boxes, radii, coverage, max_step):
    sample = ParticleSample(ids, include_velocity=False).filter(FamilyFilter("dm"))
    frames = {k: None if sim is None else sample(sim) for k, sim in outputs}
    tracks = particle_trajectories(frames)
    return splashback_events(
        tracks, radii, times_gyr=ages, centers_kpc=centers, boxsize_kpc=boxes,
        coverage_kpc=coverage, max_step_gyr=max_step,
    )
```

`outputs` yields (snapshot number, snapshot or `None`) pairs. Use mappings
from snapshot number to cosmic age in Gyr, physical centre vectors, physical
cubic periods, entry radii and complete outer radii in kpc. Lengths other
than centres can also be constant. Omit centres for pre-centred coordinates
and periods for isolated data. Hold the orientation fixed. Convert raw
comoving catalogue coordinates and periods at each epoch, including any
factors of $a$ and $h$. Particle queries already convert the measured fields.
The minimum image is recomputed relative to the moving centre at every output.
The example skips velocity reads. Use the default `ParticleSample(ids)`
for velocity-constrained turns. All measured frames must use the same option.
Position-only tracks retain `velocity=None`. They cannot supply relative
velocity, ram pressure or six-dimensional phase-space densities.

With a detached [branch StudyTable](database.md) use
`tracks = particle_trajectories(table, "dm")` in place of the frame loop.
The column must contain `ParticleSample` results for the same query at each
output. Inspect `table.timeline.cell((snap, number), "dm")` for the original
measurement. `events.refs` and `frame_reasons` retain provenance and gaps.
Check which particles the study could access, especially for member-only
branches. An omitted output number breaks continuity unless explicitly
allowed by `max_snapshot_gap`. Always choose `max_step_gyr` from a cadence
study. Omitting this limit or the coverage records a warning.

### Read the evidence for each ID

1. Entry needs a transition from $r\geq R$ to $r<R$ with decreasing
   physical separation. Starting inside yields `left_censored`. A crossing
   caused by boundary expansion alone yields `boundary_sweep`.
2. Each turn needs two consistent radial steps on either side. The default
   minimum excursion is 2% of the entry aperture. A pericentre also requires
   angular progress of at least 60° from the last exterior direction in
   the sampled neighbourhood. Set `max_pericentre_cos=None` to disable
   this rejection of same-side oscillations. These cuts select a population
   and can lose wide or poorly sampled passages. An earlier exterior
   reversal with two inward and two outward steps and sufficient angular
   progress from the start of the two inward steps gives `prior_reversal`.
   Later samples of this particle remain unclassified.
3. By default, a local quadratic uses actual time intervals. A tied pair
   uses its midpoint. An unsafe vertex retains the sampled extremum.
   `pericentre_sampled` and `apocentre_sampled` identify these fallbacks.
   The `*_bracket` fields hold snapshot pairs, with −1 for absent endpoints.
   The `*_span` values give the maximum radial offset to either bracket
   end in kpc. They diagnose sampling and carry no confidence level.
   The direction uses the interpolated Cartesian offset. The effective
   coverage radius varies linearly between the same two samples. The
   periodic limit excludes half the box even after unit conversion.
4. Optional `velocity_frame="proper"` uses physical velocities including
   expansion. For `"peculiar"`, also provide `hubble_kms_mpc`. Subtract
   `center_velocities_kms` in the same convention, unless the velocities
   are already relative. Proper velocities must refer to the same
   periodic image as the displacement. Only the peculiar case adds
   $H(t)\,\Delta\mathbf r$.
   A velocity reversal constrains a cubic in $r^2$ using
   $2\,\Delta\mathbf r\cdot\Delta\mathbf v$. An earlier reversal on the
   same leg, an inconsistent stationary point or a velocity reversal
   outside a pair of tied extrema prevents confirmation. With velocities
   enabled, `first_infall` also requires inward physical radial velocity.
5. Inspect `events.reasons` by ID. Unresolved reversals, gaps and missing
   confirmation cannot be repaired by selecting a later cycle. A measured
   pericentre still establishes orbiting even without an apocentre.

```python
def populations(events, snapshot, sim):
    particles = sim.dm
    masks = events.masks(snapshot, ids=particles[events.id_field])
    return particles[masks["first_infall"]], particles[masks["orbiting"]], masks
```

Masks are disjoint and retrospective. `first_infall` means a continuous
observed approach before a confirmed or candidate first pericentre.
`orbiting` starts at the confirmed pericentre and can include particles
outside the halo. `missing` denotes an absent query at that output.
`unknown` includes untracked IDs, censored or ambiguous phases and samples
outside the usable region. Preserve all four counts. The first orbit is
conditional on the observed history. No binding energy is inferred.

## Time, direction and recent growth

```python
import numpy as np
from pynbodyext.properties import splashback_radius

def compare_epochs(events, targets, masses, scales):
    axes = np.vstack((np.eye(3), -np.eye(3)))
    for k in targets:
        result = splashback_radius(
            events, k, masses_msol=masses, scale_factors=scales,
            directions=axes, percentile=75, resamples=512, seed=11,
        )
        yield k, result
```

Use total enclosed masses in solar masses matching the reference aperture
and dimensionless scale factors. The default crossing time is
$t_{\rm dyn}=2\sqrt{R^3/(GM)}$. Supply `dynamical_time_gyr` directly when
appropriate. With both histories, `gamma` measures
$\Delta\ln M/\Delta\ln a$ over one crossing time by interpolating both logs
in cosmic time. Read `growth_status` independently. The first observation
after a gap can start a growth interval. A gap within the interval or a
missing endpoint prevents a measurement. Compare `ratio`,
`angular_scatter` and `gamma` across supported epochs and haloes with
consistent selection. Overlapping windows are correlated. Changes in the
reference density can cause apparent mass growth.

- Each unique ID contributes its first query only. A Gaussian of width
  `smoothing * t_dyn` (default 0.2 crossing times) cuts off at three widths.
  Optional nonnegative `weights` in query order multiply this kernel. The
  weighted empirical inverse CDF defines the percentile. Report `mean`,
  `percentile`, `weighted_time_gyr`, `count`, `effective_count` and
  `time_weight`. Both effective count and the sum of time weights must
  reach ten by default. There is no endpoint extrapolation. A break in
  the branch timeline at or before the target leaves the event sample empty
  with an `incomplete_history` warning. An established pericentre can still
  identify an orbiting particle when it reappears. `event_time_offset`
  means the weighted event epoch differs from the target by more than
  one kernel width. A successful support check can coexist with this
  warning. Check the effective epoch before interpreting a time trend.
- `spread` describes the weighted event distribution. `interval` and
  `mean_interval` use uniform ID bootstrap draws retaining their weights.
  Correlated streams, missed events, orbit interpolation and frame errors
  lie outside those intervals. Inspect `coarse_sampling`,
  `time_window_clipped`, `interrupted_tracks` and `left_censored`.
- Directions use nearest unit axes at first apocentre. Normalize accepted
  axes to remove length roundoff before assigning events and integrating
  areas. The first axis wins ties. Each cell has its own `sector_status` and bootstrap interval.
  For axes surrounding the origin with every cell supported,
  $R_V=\left(\frac{\sum_i\Omega_i R_i^3}{4\pi}\right)^{1/3}$ integrates the piecewise constant
  map. `solid_angles` are in sr. `angular_scatter` divides the area-weighted
  standard deviation by the area-weighted mean. `volume_interval` resamples
  within cells. Missing cells stay NaN. Rotate and refine the grid to test
  stability. The discretization cannot establish a continuous caustic.

For numerical controls and measured sensitivities see
[the verification record](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0086/en.md#verification).
