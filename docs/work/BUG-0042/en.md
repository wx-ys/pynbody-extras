# BUG-0042 · Keep saved inputs and calibrated bin membership consistent across replay

[Decision](../../adr/0107-result-origins-and-axis-calibration.md) · [Handoff](handoff.md)

## Scope

L15.42 closes the integrated review on 1c9f09d0 after #201. Revisit publication, parameter calibration and observation replay together. Retain the independent controls from BUG-0028, BUG-0031 and BUG-0032. Check the merged work from BUG-0028 through BUG-0041 at its declared scope. Leave the real tree validation and logical snapshot proposals separate.

## Reproduction on the merged base

- Save two fresh mass sums of 9 and 4 solar masses at distinct stable aliases. Read the first pin and accidentally pair the result with the second receipt using dataclasses.replace. A manual save under the second address succeeds in memory and SQLite. Its current value changes from 4 to 9. The same happens with an unpinned replacement. Replacing the execution identity with the alias is also accepted.
- On gas at x = 0.25, 0.75 and 1.5 kpc, with masses 1, 3 and 5 solar masses, take one generated bin from 0 to 1 kpc a calibrated at a = 0.5. The target has a = 1. Both the live and rebuilt axes end at 1 kpc and contain two rows. At velocities −5, 5, 5 km/s and a systemic velocity of 5000 m/s the spectrum on [−10, 0, 10] km/s is [1, 3]. A physical upper limit of 0.5 kpc gives one row and [1, 0].
- A calculated column [0.5, 1.5, 3] kpc a at a = 0.5 represents the same positions. A 1 kpc cut selects one row instead of two. Explicit bounds carrying the same label but another epoch can silently relabel the bins.
- In the first integration run one masked calculated column still selected the wrong rows. A copy inside a managed frame dropped the calibration. A fully valid masked 2500 m/s/h scalar at h = 0.5 gave 5 km/s alone, 2.5 km/s in a pipeline and 5 km/s after reconstruction.
- With no active scale factor, a physical limit carrying an unrelated reference epoch can inherit that epoch as the target. A 1 kpc limit from a = 0.5 is accepted as 2 kpc a if both snapshots share h. Changing h alone can turn that into a conversion error.
- Passing a default fill explicitly to a detached calibrated mask narrows it to the data type. This changes 999999 to 63 on uint8 and rounds the float32 default.

## Acceptance

- [x] Validate the independent execution input and original pinned address on a re-save. Cover mismatched inputs, unpinned substitutes, unchanged history, legitimate session aliases, repeated saves, successful nulls and failed or partial runs.
- [x] Keep calibrated masks independent of the input during scoped evaluation. Preserve default and custom fills through recipe and store round trips. Check the measured velocity and the actual channels. Version the affected execution paths.
- [x] Require the active factors needed to translate a calibrated limit into a cosmological axis. Honour scalar calibration, retain masked coordinate alignment, reject explicit bounds with conflicting units or calibration and advance the bin recipe. Test direct, composed and rebuilt measurements with physical references.
- [x] Verify both computation orders, forced recomputation, warm hits and historical pins across reopening and independent readers. Check representative costs and repeated use on the same inputs.
- [x] Run the 21 review modules, relevant integration tests, the full local suite, package checks and disclosure checks. Record matched merge commits and durable evidence for the integrated batches.

## Outcome

Re-saving a fetched measurement now checks the original typed input and pinned address before encoding. A refreshed version can still be published at the same address. Generated limits and calculated coordinates retain their physical calibration. An explicit partition with conflicting calibration is rejected. Managed copies preserve masks, fill policy and the factors needed to convert the data.

Bin1D and both execution scope revisions advance to 2. In the cross-version SQLite control the old pins retain [1, 3] solar masses and 2.5 km/s. The new addresses hold [1, 0] solar masses and 5 km/s for the two respective controls. Recompute affected measurements from original inputs. No old result is rewritten.

The [decision map and controls](../../design/measurement-replay.md) cover the merged batches. See the [verification record](handoff.md) for test counts, resource measurements and limits. This is a review of the specified paths. Production deployment and a stable release require independent validation.
