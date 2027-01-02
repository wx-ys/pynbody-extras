# ADR-054 · Weighted measurements and query identity

Original proposal · FEAT-0065 · Implementation merged · [PR #107](https://github.com/wx-ys/pynbody-extras/pull/107)

Use positive finite weight times the native measure (one observation, a cell-centred kernel contribution, or physical chord length). Exclude missing pairs and zero weights before normalized reductions. Reject negative input weights at public normalized queries, including pairs whose sum vanishes. Preserve signed sums and the historical scalar helpers. Reconstruction can cross zero inside a cell. Restrict its distribution to the positive interval. Minima and maxima take no explicit weight. Use population moments and undefined skewness for a point mass.

The previous SPH mean used upstream renderer pixel assignment, which can disagree with dispersion and percentiles even for a single particle. Default to the same centre-sampled pairs for all reductions. Keep the upstream renderer available with explicit `sampling="pynbody"` for reproducing its documented comparisons. Match the renderer tests to that choice. Update the shared-ray fixture to supply admissible weights and test negative rejection separately. Retain the zero-weight test with actual zero support.

Distinguish historical linear interpolation (`p50`) from the inverse empirical distribution (`icdf50`) for particle queries. Express the choice in eager keys, saved names and caches. The same inverse on rays includes continuous pieces as in ADR-053. Retain display names separately from canonical tokens. Keys for literal dotted fields must survive round trips. Share sorted samples and moment accumulators within a batch only. Invalidate eager calculation signatures for changed numerical behavior.

Direct projection and View use the same validation. Reject a weight on an integral or coverage map instead of silently discarding it. The column test continues to check its unweighted value and now checks rejection separately.

The analytic limiter fixture now supplies a zero lower bound on input density. The same positive clipped function and its analytic integrals remain the reference. Exercise rejection of negative cell data separately from the zero-support case. Preserve the identities of count, ordinary sums and density-only eager measurements, which use unchanged reductions.
