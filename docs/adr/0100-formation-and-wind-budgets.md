# ADR-100 · Stellar formation epochs, signed transport and wind percentiles

[简体中文](0100-formation-and-wind-budgets.zh-CN.md) · BUG-0036 · 2027-01-02

## Decision for review

### Formation times

Prefer the supplied time field. When the default tform is absent, compute each distinct positive aform through the public scalar pynbody cosmology age operation in the snapshot cosmology, then scatter back to the selected rows. Exclude nonpositive scales before conversion. This keeps the accuracy of one epoch independent of how many other stars are present. It trades the long-array interpolation shortcut for one integration per distinct scale factor. Reuse supplied physical formation times for repeated work on very large populations. Never infer an observation time from a masked value.

A recent rate divides the birth mass inside the inclusive window by its full duration. It is distinct from the instantaneous gas estimate. A rate measured at the current time does not identify which stars drove the outflow.

### Direction and wind samples

Evaluate the radial dot product in double precision. Bound cancellation using the sum of the absolute component products, the precision of both inputs and a three-term dot-product rounding bound. The expansion term depends on the position precision alone. A direction within that numerical bound is unresolved and contributes zero signed radial speed. WindProfile reports the affected positive-mass count and mass by shell and zone before the user's speed cut. A small unambiguous projection remains eligible. This diagnostic describes rounding in the supplied frame. It does not model velocity or centre uncertainty.

Sum equal-speed weights before measuring a percentile, independently for each angle, shell, projection and weighting. The default inverted_cdf selects the first speed reaching the requested fraction of positive weight. The interpolated option uses the library's shifted cumulative interpolation on distinct speeds. For speeds 1, 2, 4 with flux weights 1, 2, 4 the two medians are 4 and 2.5. Keep the method in both the recipe and the returned definition. The two conventions need separate comparisons.

### Transport and loading

Form signed products in native units and sum with compensated precision before dividing by width and converting rates. Reduce the combined net directly, even when reporting separate inflow, outflow or planar sides. Rounded partial rates can lose a small residual. Rounding that already occurred in individual products cannot be recovered.

Tracer masses may be transported separately. When also reporting a metal mass or a total-gas metal fraction, an alternate parent column must agree row by row with total particle mass in common units. Allow half a machine epsilon for each stored floating column plus four double-precision epsilons for unit conversion, with no absolute floor. A field name alone is insufficient. Verify the scientific meaning of the metal field separately.

MassLoading takes an outward transport and a scalar nonnegative stellar rate. Normalize all mass rates in solar masses per year, preserve undefined ratios at a zero denominator and own independent copies of the arrays used to report the ratios. Verify family, spatial selection and clock before interpreting a loading factor.

## Impact

| Measurement | Version | Recompute when |
| --- | --- | --- |
| StarFormationRate, StarFormationHistory, StarFormationLaw | 1 → 2, 3 → 4, 0 → 1 | Formation times come from aform or a wrapped clock |
| ChemicalEvolution and the stellar branches of binned star formation | 2 → 3 and 1 → 2 | Birth epochs affect membership. Instantaneous gas queries stay at version 1. |
| RadialMassFlux, RadialTransport, PlanarTransport | 2 → 3, 3 → 4, 2 → 3 | Near-cancelling rates, uncertain radial signs or alternate parent masses |
| WindProfile | 2 → 3 | Quantile convention, velocity support or signed net flow |
| MassLoading | 0 → 1 | Unit conversion or shared upstream arrays |

Keep historical pins. Recompute from the original inputs when comparing versions. Interpolation retains the old convention on distinct speeds. Old order-dependent ties have no unique result to reproduce.
