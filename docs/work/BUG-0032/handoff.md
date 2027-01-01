## 2027-01-01 — Stage 2

- State: in-progress
- Baseline: PR #190 merged at 045a35bf. Local Python 3.11.15, pynbody 2.8.0 and NumPy 2.3.5. Start with L15.42 §2.3 and L15.26 S01–02. Compare against explicit physical values and exact ordered memberships.
- Next: Reproduce the shared input failures before changing the owners. Validate each group and the combined branch before one PR.

## 2027-01-01 — Physical inputs

- Ten failing controls reproduced on the merged baseline. Resolved scalar quantities now keep the source calibration, including indexed columns. Missing required values fail before extraction. Masked rotation speeds split the curve.
- The first pass displaced an existing float32 aperture boundary. Preserve native precision for those frozen axes and test both sides of the inline limit.
- 198 focused tests passed, including replay, cache hits, PPV spectra, stellar rates, shock jumps, binding energy and the catalogue mass cut. Next check coordinate validity, exact membership and frames.

## 2027-01-01 — Membership and field roles

- Reproduced 16 failures in interval ordering, quantile membership, missing coordinates and unknown filter decisions. Measured masses now distinguish exact IDs around 2^53. The bin and selection sweep passed 577 tests.
- Reproduced the change of hydrogen fraction from 0.75 to 0.01 on both warm and lazy AREPO reads. ADR-096 records the named vector policy. Native rotation keeps the pynbody stack. Selection replay now includes the actual field names.
- 322 focused tests passed together, including restoration, selection replay in a reopened database, family fields, package contracts and the previous input controls. Next verify periodic grids, ray lengths and tabulated support.
