# ADR-076 · Halo boundaries and orbital evidence

[简体中文](0076-halo-boundaries.zh-CN.md) · [FEAT-0086](../work/FEAT-0086/en.md)

Implemented in PR #170 under [ADR-067](0067-framework-boundaries.md).

## Density and dynamics answer different questions

[Adhikari et al. (2014)](https://arxiv.org/abs/1409.4482) relate the
first return to mass growth in a spherical collapse model.
[Diemer & Kravtsov (2014)](https://arxiv.org/abs/1401.1216) measure the steepest
logarithmic slope in the total density. [More et al. (2015)](https://arxiv.org/abs/1504.05591)
relate the outer caustic to apocentres. Angular momentum, substructure and
ongoing accretion spread these events over a range of radii. The recent
[review by Han (2026)](https://arxiv.org/abs/2603.02852) distinguishes several
physical boundaries. Keep three separate quantities in the API.

- A profile Post measures the minimum of d ln ρ / d ln r. Fit a cubic in
  local log coordinates, or fit shell averages of the truncated Einasto
  component of [Diemer (2023), eq. 9](https://arxiv.org/abs/2205.03420)
  plus a power law and a fixed background (eq. 10). The outer term is a
  finite-range approximation. Fixing the shape exponents avoids trying to
  constrain seven correlated parameters from one noisy halo.
- The fitted truncation parameter describes the inner component alone. It
  can differ substantially from the total slope minimum. Report both,
  expose competing minima and suppress detections at the search limits.
  Count usable truncation fits independently when resampling. Restricting
  the slope search must not condition the truncation uncertainty.
- A detached history analysis measures the distribution of first apocentres
  following an observed inward crossing and first pericentre. No density
  minimum, fitted component or instantaneous phase-space classifier can
  supply a missing event. [Vladimir et al. (2025)](https://arxiv.org/abs/2506.09146)
  explore classification with limited snapshots. Such predictions would
  require independent training and validation.

A geometric bin centre alone is insufficient for the local derivative on
unequal logarithmic widths. Even a pure power law can acquire a spurious
minimum. For each window infer a reference exponent s from its two end
shell averages. For log half-width h, the shell average of r^s divided
by its value at the centre is sinhc((s+3)h) / sinhc(3h), with
sinhc(x) = sinh(x)/x and sinhc(0) = 1. Remove this factor before fitting
the local cubic. It cancels for equal widths. This correction is exact
for a power law and approximate for a curved profile. Repeat it for
each perturbed profile.

The orbiting and infalling distributions overlap in radius
([Salazar et al. 2024](https://arxiv.org/abs/2406.04054)). An instantaneous
radial-velocity sign cannot distinguish an inward leg of a later orbit
from first infall. A gas shock may also be displaced from the dark matter
boundary ([Sen et al. 2026](https://arxiv.org/abs/2602.18609)). Keep gas
observables independent.

## Evidence and selection

[Diemer (2017), §§4–5](https://arxiv.org/abs/1703.09712) motivates multiple
samples on both sides of an extremum, a local Gaussian time kernel, separate
percentiles and explicit resolution checks. Use physical separation from the
moving centre, with the minimum image at each epoch. This permits nonuniform
outputs without assuming a convention for peculiar velocities or adding a
second expansion term. Use a three-point quadratic for a resolved turn and
retain its outer sample times. Optionally constrain a cubic in squared
separation with the two physical derivatives bracketing a velocity reversal.
Squaring avoids dividing by radius at a central passage. Peculiar velocities
require the expansion rate and the local relative displacement. Check
consistency with the surrounding observations. An earlier velocity reversal
on the same leg conflicts with a later candidate. A stationary sample
must have the correct one-sided curvatures. Interpolate the effective
radial coverage and direction at the same event time. Never interpolate
through a coverage gap.
[Diemer (2022), §2.4](https://arxiv.org/abs/2112.03921) uses angular progress
to disambiguate pericentres. Check angular motion against the pre-entry
direction and retain uncertain classifications. Evaluate the largest
angular separation around the turn because a rapid passage can return near
the incoming direction by the second outgoing observation. A previous observed
pericentre still provides positive evidence for orbiting after a gap.

A resolved exterior reversal can precede the first entry. When two
descending and two ascending steps and the angular test support it, censor
the track from that reversal as `prior_reversal`. Use the start of the two
descending steps as the angular reference for this check. It is evidence
against a unique first approach, insufficient to establish a bound orbit.
Initial expansion followed by inward motion is still allowed.

This conservative entry-selected sample excludes some wide pericentres
and trajectories already inside at the start. Selection by final membership
can also remove high apocentres. Preserve query order, zero or missing
support, exact integer IDs, branch receipts and interruption reasons.
Deduplicate events by ID in first-query order when estimating a population
statistic. Use the inverse weighted empirical CDF to preserve observed
radii, including for discrete samples. This estimator, the entry cut and
the position-based turn test are explicit conventions. They can differ
from the percentile interpolation and orbit selection in Diemer (2017).
Use the measured age of the weighted events and warn at the time limits
and when the age differs from the target by more than one kernel width.
Invert the CDF with the original weights. Normalize separately for averages.
A rounded common divisor can change which radius reaches a CDF jump.
Remove zero weights before combining the time and particle factors.
Cancel a common time multiplier independently in each angular cell.
A time kernel cannot carry events across an interrupted branch to later targets.
No extrapolated future passages or automatic merger exclusions are supplied.
Check the centre track and repeat with a stable host selection during mergers.

## Angular and temporal comparisons

[Mansfield et al. (2017)](https://arxiv.org/abs/1612.01531) find nonspherical
shells and substructure bias. [Wang et al. (2022)](https://arxiv.org/abs/2206.12163)
show that directions can favour different minima. Estimate event percentiles
in angular cells around supplied unit vectors. Leave unsupported cells empty.
Only when the grid surrounds the origin and every cell has adequate
support, integrate the piecewise constant map over the spherical cell areas.
The volume-equivalent radius of this discretization uses the convention of
Mansfield et al. (2017), eq. 7. It depends on the angular grid. Neither cell
occupancy nor a finite volume proves that a continuous caustic exists.
Require both effective count and Gaussian weight sum so a distant clump of
equal-weight events cannot masquerade as dense local coverage.

[Diemer et al. (2017)](https://arxiv.org/abs/1703.09716) and
[Shin & Diemer (2023)](https://arxiv.org/abs/2210.14262) motivate comparing
the same epoch with logarithmic mass growth over one crossing time.
[Yu et al. (2025)](https://arxiv.org/abs/2507.22102) investigate other
features of the slope, including width and depth, which can probe different
parts of the assembly history. A gap leading into the first output of the
growth interval does not invalidate that output. Require uninterrupted
measurements over the interval itself. Keep growth as a measured covariate.
Do not impose a radius from an empirical growth law.

## Sampling cost

For position-only inference, `ParticleSample(include_velocity=False)` avoids
reading and storing three unnecessary coordinates per particle and epoch.
Preserve the default velocity measurement. An explicit `None` distinguishes
omission from stationary particles and from missing positions. Reject a
mixture of the two frame conventions. Gas velocities can still be measured
at observed positions, while relative velocities and ram pressures require
the target velocity. Use blocks for turn detection to limit temporary arrays.
The input trajectory and output phase matrices still scale with particles
times epochs.

A normalized particle query holds a tuple of exact integers for replay.
Encoding a separate child object and path for every ID at every output
can cost more than the turn measurement. For a plain tuple containing
only built-in integers, retain the existing ordered list payload directly
when no element is registered as a calculator node. Leave the general
encoder in charge of mixed types, subclasses and node references. This
reduces temporary allocations while retaining every ID, validation of
live parameters and the existing persistent signatures.

## Ownership

Use the radial bin host for live and saved shells, existing physical particle
queries and branch timelines for histories, and array kernels for numerical
work. The angular assignment used by gas measurements belongs in the common
vector kernel. Leave graph execution, record encoding and store semantics
unchanged. The algorithms are independent implementations based on published
equations and the tests below the public interfaces.
