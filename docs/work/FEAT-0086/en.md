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

- [ ] Measure density steepening on a live radial plan and on saved profile
  columns. Check a known profile, irregular bins, physical conversions,
  insufficient support, window boundaries, fitting and seeded uncertainties.
- [ ] Preserve track identity, output order, saved references and missing
  reasons. Resolve ordered entry, pericentre and first apocentre in a moving
  periodic frame with brackets and explicit cadence limits.
- [ ] Test both position-only and velocity-constrained turning points against
  eccentric Kepler orbits. Distinguish proper from peculiar velocities and
  reject conflicting evidence. Report the radial span of each time bracket.
- [ ] Permit a position-only particle query that skips velocity reads and
  storage. Preserve full sampling by default. Require consistent frames and
  decline velocity-dependent quantities without measured velocities.
- [ ] Separate first infall, orbiting, uncertain and absent samples. Exclude
  unresolved first events and prevent duplicate queries from inflating counts.
- [ ] Report time-local statistics, effective support, sampling intervals,
  angular variations and recent logarithmic growth with coverage diagnostics.
  Verify analytic trajectories, selection effects and temporal convergence.
- [ ] Check available simulation outputs and record limits on their use.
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

### Time and direction

A random sample of 8,192 fine particles at 0.8–2.5 reference radii around
halo 274 at output 98 (seed 42) all had positions at output 99. The two
outputs span only 0.1365 Gyr. There were 5,626 without entry, 2,400 already
inside, 164 entrants without confirmed pericentre and two boundary sweeps.
The result is `insufficient_events` and NaN. These outputs cannot validate
a dynamical radius or a growth trend in real haloes.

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
