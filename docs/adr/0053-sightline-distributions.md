# ADR-053 · Sightline distributions and query keys

Original proposal · FEAT-0064 · Implementation merged · [PR #105](https://github.com/wx-ys/pynbody-extras/pull/105)

## Decision

Resolve a View query at construction using the bin pipeline syntax, an explicit set of supported built-in reductions and camera-specific operations. Keep the requested key as the output name and save the ordinary four projection fields. Never interpret raw volume field access or reload a formula from a display label. Particle totals, arbitrary transforms and custom reducers require separate scientific definitions and are rejected.

On camera rays the measure is positive finite weight times physical length, with unit weight by default. Use the left inverse of its normalized cumulative distribution in field space, including constant plateaus as atoms. End percentiles return limits of positive support. This makes subdividing a constant chord invariant and preserves the independent historical BinND interpolation rule. Split linear fields at limiter and weight crossings. Each piece contributes a quadratic cumulative function or an atom. Group requests by field and weight and share ordered endpoints. Keep the numerical C++ kernel optional. RMS is the square root of the second raw moment. Skewness is the third standardized population moment and is undefined at zero variance.

Keep existing validity and masking policies, require physical registration of panels, and reject ambiguous units before conversion. Preserve ordinary request signatures and keep transfer sampling separate from scientific integrals.
