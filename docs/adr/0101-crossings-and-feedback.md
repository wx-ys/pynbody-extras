# ADR-101 · Aperture crossings, composition and feedback decisions

[简体中文](0101-crossings-and-feedback.zh-CN.md) · BUG-0037 · 2027-01-02

## Decision for review

### Particle tracks

Use one physical membership calculation for both recycling and first infall. The aperture can move. A present point belongs inside only when its distance is smaller than the radius and distinguishable from the surface at the precision of the supplied inputs. A point on the surface is outside. Expose a boundary mask so that an inferred transition can be checked against its supporting samples. Use a stable norm near the decision and account for input rounding and unit conversion locally. There is no fixed length tolerance. Missing rows are neither inside nor boundary samples.

Keep integer query IDs for identity. A separate optional key_fields selection takes frame-local integer columns, such as ParentID, and keeps their exact values in keys through sampling and assembly. Always apply the presence mask before joining. Repeated queries and repeated hosts are legal. A host can change without changing tracer identity. An integer outside the consecutively representable range of a double must not pass through continuous fields.

Keep the existing bracket and coverage logic. The same stationary particle can leave and re-enter a moving aperture. A geometric cycle alone cannot establish a wind origin, material return or returned mass. Report the centre, periodic handling, aperture history and sampling times when interpreting it.

### Chemical measurements

Require finite positive atomic masses on a common scale. Masked calibration data cannot be filled from hidden values. The number ratio of summed elemental masses uses the inverse atomic mass ratio. ChemicalEvolution instead averages valid particle logarithms with mass weights. These estimators need a consistent solar calibration to compare and need not agree.

Apply the composition budget per particle before summing. With a declared total metallicity Z, require Fe + O ≤ Z and H + Z ≤ 1. In its absence require H + Fe + O ≤ 1. Allow an unmeasured remainder and roundoff at the precision of the contributing columns. The fractions must describe disjoint elements of one parent mass. Other conventions require an explicit conversion upstream.

### Black hole feedback

Retain the high state at equality. Expose the ratio actually used for selection, the threshold and a mask for the numerical transition. Treat unresolved comparisons as equality. Check clear offsets on either side. Feed the Bondi rate only to the selector when supplied. Both luminosity and model power use measured rest-mass inflow. Neither is an integral of deposited energy. Preserve the existing source calibration in signatures and replay.

## Results affected

| Measurement | Version | Recompute or check |
| --- | --- | --- |
| ParticleSample | 1 → 2 | Use key_fields to resample wide auxiliary identifiers. Recompute crossing brackets near a boundary. |
| AbundanceProfile and binned abundances | 0 → 1 and 1 → 2 | Replace any missing calibrations with measured or justified values. |
| ChemicalEvolution | 3 → 4 | Check composition per particle before reusing a profile. |
| BlackHoleAccretion | 0 → 1 | Check the selected state and power near the transition. |

Keep pinned measurements intact. Detached event functions have no independent calculator version. Record the analysis revision with the bracket results. Earlier floating measurements cannot recover missing identifier bits.
