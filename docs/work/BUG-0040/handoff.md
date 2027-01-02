## 2027-01-02 — Codex / Windows

- State in-progress. Branch codex/spatial-rendering-statistics-products from d9a824ac.
- Replayed L15.37–39 under locked Python 3.11.15, NumPy 2.3.5 and pynbody 2.8.0 with a new native build. The exact corner, thin layer, cell centre and camera examples already passed. Six findings remain. See the bilingual item.
- Next add regression tests before changing the owning functions. Keep geometry, scientific integrals, rendered colours and missing values separate.

## 2027-01-02 — Codex / reproduction and repair

- State in-progress. Added 96 regression cases across three new test modules. The tree of the previous batch matched the merged baseline. Running the final controls there in a temporary directory with its native test helper gave 64 failures (11 transfer, 24 quantile, 29 product) and 32 passes. The targeted run on the updated tree passed all 298 cases, including the 96 additions.
- Replayed the review examples. The reverse corner hits the same two cells, the uniform medium gives 0.9856304 K in either direction and a real thin missing layer still gives NaN. Both cell-centre inputs give 42 K. A camera on the internal face sees 8 Msol/kpc². Transfer tests cover adjacent float64 values, compound units and native coefficient batches of 1,536 elements. Scalar integrals remain independent.
- The first exact-CDF implementation broke an existing ten-way mass subdivision test. Restored the same-coordinate equal-share convention without merging unequal or spatially distinct weights. A direct and a batched particle query retain uint64 weight differences through selection. The optical-depth median crosses a gap only with a positive tail. Independent checks matched 7,680 Fraction results on distinct support and 486 cancellation-heavy sums against math.fsum. Checked uint64 limits in a field longer than the FITS conversion buffer.
- An existing regression required a fixed pre-release hash for default containment. ADR-104 retires that part of ADR-062 during pre-release development. Use class versions for ParamContain and WindProfile, including interpolation, and keep shared serialization unchanged. Replace the old fixed-key assertion with an explicit version boundary. Update the two version tests for PotentialExpansion and SightlineAbsorption. The former uses the changed automatic scale. The latter has a separate gap regression.
- Twelve recipe round trips passed in each of two isolated environments. Render, discrete bin query, both containment methods, both wind methods, formation history and automatic potential changed addresses. Count, p50, scalar observation and cylindrical potential stayed the same. In a temporary SQLite database the pinned containment and bin outputs stayed at 0 after new evaluations stored 10 at separate addresses. Reconstructing the previous containment calculation from storage emitted the standard class-version warning. No saved results were migrated.

## 2027-01-02 — Codex / verification

- State review. Branch codex/spatial-rendering-statistics-products from d9a824ac. Final class revisions use the existing calculator serializer. No compatibility or migration layer.
- First integration runs caught equal subdivision and the containment and spectral version expectations. Updated the cases as described above. Reran the final branch including data and slow tests in four disjoint groups across 614 modules. a-d 2438 passed, e-o 3081 passed, p-r 2229 passed, s-z 3572 passed. Total 11320 passed and 11 optional pandas cases skipped. All 101 tests in those six modules passed separately with pandas and the same branch source.
- Used the Makefile equivalents through uv. Checked locked dependencies, distribution metadata, Ruff, both mypy runs, import boundaries, generated disclosure and the 410-tool documentation audit. Generated the active index independently of the unrelated expired items.
- Limits include floating-point overflow, the representable precision of stored inputs and products already rounded by previous writers. No external PostgreSQL run or production incidence estimate. Next step is hosted verification and review of [ADR-104](../../adr/0104-sampling-quantiles-and-field-precision.md).

## 2027-01-02 — Codex / integration

Verified [#199](https://github.com/wx-ys/pynbody-extras/pull/199) (`f30c1394`) in the history of `1c9f09d0`. The integrated rerun passed [the transfer boundaries tests](../../../tests/test_transfer_boundaries.py) and [the quantile support tests](../../../tests/test_quantile_support.py). Closed at the documented scope.
