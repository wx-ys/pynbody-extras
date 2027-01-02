# ADR-102 · Spectral support and observation geometry

[简体中文](0102-observation-inputs-and-geometry.zh-CN.md) · BUG-0038 · 2027-01-02

## Decision for review

### Absorption and PPV

The positions of the 5th, 50th and 95th percentiles use the first edge reaching each cumulative target. A channel of zero weight contributes no interval of probability. When a conversion of coordinates makes the plateau ambiguous, account for rounding of its edges in the original integration coordinate. A subdivision of a uniform segment contributes no extra uncertainty from its interior edges. Preserve distinguishable deficits and excesses. Use the supplied column integrals directly for optical-depth weighting on a sightline. Keep the same equivalent width, linear velocity convention and limited wavelength or velocity window.

A PPV channel already contains an integral. Sum the requested pixels with their weight units. Unknown aperture membership or a missing requested channel prevents a complete integral. A missing channel outside the aperture has no influence. No renormalization of a finite spectral window.

### X-ray observations

Use a finite nonnegative dimensionless redshift for spectral compression, the calibrated table, distances and flux conversion. Check units before comparing the two redshifts. Equivalent unit scales must give the same calibration. Treat the observed band limits as metadata for the integrated spectrum. Preserve those limits and the sky edges when the upstream mapping changes. The assumed response still requires exposure and area. Count predictions depend on that response.

### Single-plane lensing

Check availability and units before accepting positive infinity as a foreground source. Accept bare physical surface densities and values with compatible units. Keep the existing portable foreground marker. Propagate a missing projected density as an unknown convergence. The output owns the geometry needed to integrate it, including repeated references to the same axis. Copy only the selected metadata, edges and area array. Do not copy unrelated particle or map data.

Background subtraction remains uniform. An unobserved inner mass leaves the enclosed contrast undefined. A foreground source has zero efficiency where the surface density is known.

## Versions and affected work

| Entry | Method version | When to recompute |
| --- | --- | --- |
| SightlineAbsorption | 1 → 2 | A percentile lies on a gap or the supplied channel columns determine the optical-depth weights. |
| PPVSpectrum and PositionVelocity | 1 → 2 | The input cube carried missing samples or wrapped weights. |
| XRayBands and XRayObservation | 1 → 2 and 0 → 1 | A redshift carried units or the source metadata changed after measurement. |
| LensingProfile and LensingMap | 0 → 1 | Before reusing an ambiguous foreground calibration or a map with shared geometry. |

The stand-alone absorption_line has no recipe version. Record the analysis revision when comparing line widths. Existing pinned outputs stay readable. An old foreground marker alone cannot identify a lost unit. Recover it from the original inputs.
