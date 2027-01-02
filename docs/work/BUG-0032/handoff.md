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

## 2027-01-01 — Geometry and table support

- Reproduced a periodic interior mass moving to the wrong cell, a reversed corner ray acquiring a peak of 100 instead of 1, and equal hydrogen densities changing table support. A separate live gas test reproduced the endpoint rejection in XRayBands.
- Preserve interior coordinates, use the source unit to compare table endpoints and retain a positive segment for real thin cells. Build inclined orthographic rays relative to the camera centre when the axes permit it. The native walker resolves close crossings by compensated cross-products. The Python path compares fractions of the supplied binary values.
- A first fallback sent ordinary native batches to Python. Kept native traversal and added independent controls for cell order, positive lengths and transfer. A translated-coordinate sweep then exposed cancellation even when the order was clear. Rebuilt the kernel after extending the precision check to cover length subtraction.
- 578 combined cases passed on the rebuilt kernel. Both implementations agreed with an independent rational reference on 1,920 rays over six axis orders, four translations, two directions and perturbed corners. Separate optional pandas checks passed 101 cases.
- The input sweep also caught loss of calibration for long frozen axes and masked bin selectors. Added short and long replay controls and tests of both selection entry points.
- Limits include floating-point input coordinates, the original native semantics for historical frames and the need to declare custom spatial vectors. No separate human approval is recorded. Next run the branch checks and submit the combined change for review.

## 2027-01-01 — Integration findings

- Stage 2 is ready for review. The initial full run found three historical address checks and two float32 phase-count failures. The affected tests stayed in the suite.
- Recreated the unversioned interval and rotation declarations in the historical fixtures. The three original digests are unchanged. Strict recipe loading rejects incompatible versions. The existing study still returns its pinned particle selection after a database reopen.
- Defer spectroscopic phase conversion to the sequence resolver. The 1 kpc and 10 million K boundary particles stay in their upper shells and phases on both sides of the inline limit. A focused rerun of all five failures and neighbouring cases passed 90 tests.
- Independently compared 7,840 intervals and coordinates against Python integer comparisons. The generated open-work index matched an isolated retention run. The 17 unrelated expired items remain outside this change.
- Review the field role defaults, version boundary and close-crossing arithmetic in ADR-096. Exact comparison cannot recover precision already lost in caller-supplied coordinates. No external PostgreSQL service was used.

## 2027-01-01 — Review of PR #191

- Reproduced an ordinary PPV call hitting a pre-change cache entry, and a supported temperature at a different epoch failing its table bounds check. Advanced the affected recipe versions. Kept the masked and calibrated payload checks for other inputs.
- A previous pinned PPV result stays readable and a second current call hits the new entry. Direct, reconstructed and detached X-ray measurements use the source calibration for values and support. One step outside the density table remains outside. The focused physical-input and X-ray suites passed 30 tests.
- The maintainer accepted this direction and delegated technical review and merge after green checks. See ADR-096 for the decision and its scope. No independent GitHub approval is implied.

## 2027-01-02 — Codex / integration

Verified [#191](https://github.com/wx-ys/pynbody-extras/pull/191) (`3d149027`) in the history of `1c9f09d0`. The integrated rerun passed [the physical inputs tests](../../../tests/test_physical_inputs.py) and [the measurement membership tests](../../../tests/test_measurement_membership.py). Closed at the documented scope.
