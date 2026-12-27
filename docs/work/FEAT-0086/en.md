# FEAT-0086: Halo density steepening, orbital splashback and particle populations

## Context

[Issue #166](https://github.com/wx-ys/pynbody-extras/issues/166) asks which halo
boundaries can be established from one mass profile or from a time series of
particle measurements. A radial steepening can combine several orbital streams,
infall, neighbours and structure in the selection function.

## Goal

Measure the interior minimum of the total logarithmic density slope and the
distribution of physical radii at first apocentre after infall. Expose the
truncation scale of a fitted density component separately. Return particle
membership at a requested epoch and support comparisons by direction and
recent growth rate.

## Expected behavior

Reuse spherical bin measurements, detached profiles, particle queries, branch
timelines and physical units. Keep the measurement frame, sampling assumptions,
support, failure reasons and uncertainty visible in the results. Existing
recipes retain their meaning.

## Non-goals

Automatic halo finding, recovering unobserved orbital events, assigning bound
status, calibrating a universal conversion between radii, and inferring a
closed caustic from sparsely sampled directions.

## Acceptance criteria

- [x] Measure density steepening on a live radial plan and on saved profile
  columns. Check a known profile, irregular bins, physical conversions,
  insufficient support, window boundaries, fitting and seeded uncertainties.
  Estimate truncation intervals independently of slope detections.
- [x] Preserve track identity, output order, saved references and missing
  reasons. Resolve ordered entry, pericentre and first apocentre in a moving
  periodic frame with brackets and explicit cadence limits.
- [x] Test both position-only and velocity-constrained turning points against
  eccentric Kepler orbits. Distinguish proper from peculiar velocities and
  reject conflicting evidence. Report the radial span of each time bracket.
- [x] Permit a position-only particle query that skips velocity reads and
  storage. Preserve full sampling by default. Require consistent frames and
  decline velocity-dependent quantities without measured velocities.
  Avoid per-ID encoding objects for plain integer queries. Preserve exact
  signatures, parameter validation and registered node references.
- [x] Separate first infall, orbiting, uncertain and absent samples. Exclude
  unresolved first events and prevent duplicate queries from inflating counts.
- [x] Report time-local statistics, effective support, sampling intervals,
  angular variations and recent logarithmic growth with coverage diagnostics.
  Avoid smoothing across interruptions in the branch timeline. Verify
  analytic trajectories, selection effects and temporal convergence.
- [x] Check available simulation outputs and record limits on their use.
  Supply paired guidance, reproducible examples, review evidence and a PR.

## Design notes

See [ADR-076](../../adr/0076-halo-boundaries.md). Keep the existing profile host
and history analysis interfaces. No additional runtime dependency is needed.

## Test plan

Start with failing public API tests. Check direct and restored measurements,
analytic and adversarial data, the documentation and release catalogue, the
fast checks and the full test suite. Compare independent controls with the
measurements and describe biases even if the numerical tests pass.

## Verification

[Run the example](../../../examples/splashback.py) and follow the
[measurement guide](../../splashback.md). The [shell controls](../../../tests/test_halo_steepening.py)
integrate known densities independently, test a pure power law and repeat
the search after storing its settings. The [tracking controls](../../../tests/test_splashback.py)
include an evolving periodic seam, censored tracks and a detached branch.
[Position-only samples](../../../tests/test_splashback_sampling.py) skip velocity
I/O. [Angular tests](../../../tests/test_splashback_support.py) independently
check unequal solid angles and failure reasons in sparsely sampled cells.

### Local density profiles

Read all available parts of each output around the first central group.
Convert catalogue lengths with the epoch's scale factor and Hubble parameter.
Combine the fine and coarse collisionless species, then repeat with only the
fine species. Use the corresponding cosmic dark matter background for the
fit. Compare 48, 72 and 96 log shells from 0.15 to 4 times the catalogue
$R_{\rm 200m}$, searching from 0.7 to 2.35. Use local windows of 9 and 13
shells, plus 17 for the two finer grids. Across 66 settings the maximum
relative deviation in density from an independent radial mass histogram
was $7.5\times 10^{-13}$ or less. The table uses both resolutions, 72 shells
and a 13-shell window. The last three lengths are divided by $R_{\rm 200m}$.

| Halo | Output | $R_{\rm 200m}$ (kpc) | Local $R_{\rm steep}$ | Fitted $R_{\rm steep}$ | $r_t$ | RMS in ln density |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 274 | 98 | 338.41 | 1.495 | 1.514 | 1.060 | 0.125 |
| 274 | 99 | 342.07 | 1.482 | 1.509 | 1.049 | 0.129 |
| 2429 | 198 | 121.64 | 1.404 | 1.841 | 1.610 | 0.192 |

For halo 274 at output 99, changing the local window from 9 to 17 shifts
the minimum from 1.566 to 1.450. Removing coarse particles moves the
fitted truncation from 1.049 to 0.915. For halo 2429, conditional 16th–84th
percentile intervals are [1.399, 1.412] locally (256 perturbations) and
[1.829, 1.854] for the fit (160 refits), with seed 2026. Competing minima,
resolution changes and model residuals dominate these small sampling errors.
No orbital radius is inferred from this table.

Repeat the 72-shell fits for all nine combinations of α in {0.14, 0.18, 0.22}
and β in {2, 3, 5}, using the full range, dropping the inner five shells,
or dropping the outer five. Out of 162 fits across the three outputs and two
selections, 116 satisfy the model constraints. The remaining 46 report
`unconstrained_fit`. For halo 2429 with both resolutions, 23 of 27 fits
constrain the model. Their slope radii span 1.671–2.165 and their truncation
scales span 1.222–1.824. These ranges quantify sensitivity to analyst choices
without assigning probabilities to the models. With the default model and
full range, the truncation interval alone is [1.592, 1.630] from 160
constrained refits. The truncation interval uses all constrained refits,
even if the slope search is shortened to exclude the minimum.

### Time and direction

For a two-output control, use only outputs 98 and 99.
A random sample of 8,192 fine particles at 0.8–2.5 reference radii around
halo 274 at output 98 (seed 42) all had positions at output 99. The two
outputs span only 0.1365 Gyr. There were 5,626 without entry, 2,400 already
inside, 164 entrants without confirmed pericentre and two boundary sweeps.
The result is `insufficient_events` and NaN. These outputs cannot validate
a dynamical radius or a growth trend in real haloes.

For a positive timeline control, store two orbits in an eleven-output branch
and save the study table. After closing the database, reload the table and
recover the original query order, saved reference and first apocentres of
13.2 and 12 kpc. A separate interruption test preserves established orbiting
labels but prevents a wide kernel from extending older events past the gap.

The [Kepler controls](../../../tests/test_splashback_orbits.py) vary cadence
and phase for 129 orbits of eccentricity 0.65. At 24 intervals per period,
maximum fractional radius errors are 0.0444 at pericentre and
$3.30\times 10^{-6}$ at apocentre using positions. Velocity constraints lower
these to 0.00366 and $3.94\times 10^{-7}$. A well-resolved apocentre can
coexist with a severe pericentre error for higher eccentricity.

An [independent integration](../../../tests/test_splashback_growth.py)
uses a growing point mass $M\propto a^\Gamma$, a matter-dominated reference
density and six direction-dependent entry speeds. At 13.25 Gyr the volume
radii divided by the reference radius are 1.051, 0.762 and 0.597 for
$\Gamma=0,1,2$. The largest relative error in the 18 recovered directional
radii is below $2.2\times 10^{-8}$ against the integrator's event roots.
The single trajectory per cell deliberately relaxes the population cuts.
This experiment checks the estimator under a prescribed force and selection.
It supplies no cosmological calibration.

### One particle population under different selections

A local control uses 32,768 eccentric two-Gyr orbits with a semimajor axis
of 10 kpc in a fixed point potential. Draw isotropic major axes, let the
eccentricity be $0.47 + 0.16 z^2 + 0.22 U$ for axis component $z$ and a
uniform deviate $U$, and draw pericentre times uniformly from 0.85 to
1.55 Gyr. Shuffle the particle order at each of 65 outputs spaced by
0.05 Gyr. Use seed 12974 and the default cuts with a 10 kpc entry radius.
At 2.2 Gyr a complete 20 kpc sample recovers all first apocentres and a
75th percentile of 16.875607 kpc. Inverting the weighted distribution of
the exact events gives 16.875602 kpc. All six Cartesian sector estimates
agree with the exact directional percentiles within 0.00001 kpc.

| Coverage (kpc) | Accepted events | P75 (kpc) | Conditional bootstrap interval (kpc) |
| ---: | ---: | ---: | ---: |
| 20 | 32,768 | 16.876 | 16.871–16.880 |
| 17 | 26,234 | 16.554 | 16.548–16.557 |
| 16 | 11,732 | 15.777 | 15.773–15.780 |

The last two selections lose large turns and report interrupted tracks.
The intervals use 64 independent resamples of accepted IDs with seed 8.
For density only, add an untracked population with constant mass per unit
radius from 3 to 32 kpc. In 120 logarithmic shells from 4 to 30 kpc with
an eleven-shell window, the local minimum moves from 17.945 to 17.523 and
17.274 kpc as the added mass changes from 0.1 to 1 and 4 times the tracked
mass. Each profile flags competing minima. The selected orbits and their
apocentres stay fixed. The experiment isolates selection effects in a
prescribed potential and omits the gravitational response of the tracers.

### Review of irregular sampling

Repeat the nine-shell local derivative on 3,600 noise-free $r^{-2.4}$
profiles from 7 to 440 kpc. Use 17, 30 or 50 shells. Draw relative widths
in log radius as the exponential of independent normal deviates with
standard deviations 0.3, 0.6, 1 or 1.5 and normalize to the radial span.
Use 300 grids per combination and seed 123. Without a shell-average
correction the geometric-centre derivative identifies 1,087 false
minima. The corrected derivative identifies none. The largest absolute
slope error is below $9\times10^{-12}$.

The correction assumes a power law within each window. Repeat with the
[truncated control](../../../tests/test_halo_steepening.py), continuing
the same random sequence over 40, 70 or 100 shells and widths with log
scatter 0.3, 0.7 or 1. The exact slope radius is 203.726 kpc. Across these
2,700 profiles, for log scatter 1 the median absolute relative radius errors
among detections are 7.82%, 2.77% and 1.28% respectively. Resolution still
matters and some curved profiles have larger errors after correction.

Compare the batch event brackets with a separate scalar scan of 57,344
position histories of one to 32 frames, including repeated radii, missing
particles and coverage breaks. Disable the angle and excursion cuts to
isolate the ordering of turns. All brackets agree, including 7,569 measured
pericentres and 2,570 measured first apocentres. Also replay 30 pre-change
particle, selection and pipeline recipes. Their signatures and observations
match direct measurements with velocity sampling enabled.

### Sensitivity to resolution and particle sampling

Use 72 logarithmic shells spanning $0.04$ to $6 r_t$ with $r_t=150$ kpc,
$r_s=30$ kpc, $\rho_s=10^6$ in physical density units, $\alpha=0.18$
and $\beta=3$. At $r_t$ the power-law component with exponent $-1.4$
is 10% of the inner density. Set the background to 1% of that power-law
density. Integrate shell masses in linear radius and search from $0.65$
to $3.5 r_t$. The analytic slope minimum and the noiseless nine-shell
local estimate differ by 1.43%. With 144 and 288 shells this difference
falls to 0.23% and 0.043%.

Set the particle mass so the least populated shell has an expected 80,
800 or 8,000 particles. Draw independent Poisson counts with seed 22737,
96 profiles per setting, and perturb each profile 64 times. At 8,000
the local interval includes the noiseless estimate on the same grid
in 61 of 96 cases, and the continuous minimum in zero cases. The median
interval half-width is 0.46% of the continuous radius. With the correct
shape and background fixed, the truncated fit includes the continuous
minimum in 64 cases. Report bin and window sensitivity separately even
when counting noise is small.

Check 112 time and weight configurations by accumulating the exact
integer ratios of the input weights in sorted order. The selected
percentiles agree. The 5,376 particle bootstrap replicates give interval
endpoints within $3.6\times10^{-15}$ kpc of the independent calculation.
Construct cell vertices from bisector intersections on 24 irregular grids
of 6, 9, 15 or 25 directions. Integrating spherical triangles recovers
the volume radii within $10^{-12}$ relative error before and after
rotating and reordering the directions. This checks the discrete integral
without assuming that a real boundary is resolved.

### Sparse real histories

A further check uses outputs 30, 40, 50, 60, 70, 80, 90, 98 and 99 of
halo 274. Match 65,536 fine particles selected at output 30 between one and
four reference radii (seed 275314) and 4,096 innermost core tracers. Read
all eleven parts of each output. Every queried ID is present. The central
group and its first subhalo agree in position to within $10^{-4} R_{\rm 200m}$
at each output. All core tracers stay within the reference radius. These
checks support the centre choice without proving a unique merger history.

A consecutive-output requirement flags `snapshot_gap`. Permitting jumps
of ten output numbers while limiting each step to 0.25 Gyr flags `time_gap`.
Neither supplies an orbital radius. Relaxing the time limit to 1.7 Gyr for
a sensitivity check admits 5,612 candidate first apocentres, while 47,141
outer trajectories have unresolved first pericentres. At output 99 the
time kernel includes 2,006 events. Their weighted age is 12.271 Gyr for a
target age of 13.803 Gyr. The offset exceeds the 1.039 Gyr kernel width.
Inspect `event_time_offset`, `coarse_sampling` and `time_window_clipped`.
This selected population and cadence cannot establish a present-day
splashback radius or a relation to accretion. The separate mass-history
interpolation agrees with direct evaluation over the same interval.

As an additional sensitivity check, convert particle velocities with
the scale factors recorded in the data. Use either the mean or the
component-wise median of the core tracers as a proxy for centre velocity.
Peculiar velocities with the expansion term and independently assembled
physical velocities give identical classifications and turn brackets.
Neither velocity choice resolves events at the 0.25 Gyr limit. At 1.7 Gyr,
the two centre estimates give 826 and 819 events, with 811 in common.
For each centre, one event rejected by the position-only excursion cut
passes after velocity interpolation. The interpolant can change the measured
excursion as well as reject inconsistent turns.

## Outcome

[PR #170](https://github.com/wx-ys/pynbody-extras/pull/170) adds the
[profile and orbit measurements](../../splashback.md) and an
[executable example](../../../examples/splashback.py). The density-slope
radius, component truncation and time-local first-apocentre distribution
have distinct definitions and support checks. Repeat affected analyses
from the original profiles and particle histories after a change in
coverage, cadence, frame, estimator or selection.
