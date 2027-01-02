# BUG-0040 · Preserve physical sampling, weighted percentiles and field product precision

[Handoff](handoff.md) · [ADR-104](../../adr/0104-sampling-quantiles-and-field-precision.md)

## Context and goal

Stage 4, batch 7 addresses the accepted L15.37–39 review on d9a824ac. Preserve scientific support across equivalent units, hidden data changes and storage layouts.

## Actual behavior and reproduction

The corner, 350 pc cell centre and 700 pc camera examples already agree with their physical controls. A transfer window ending at 100 pc still includes 0.1 kpc. A masked third value changes the median of 0 and 10. The last unit of weight can move a discrete median.

```python
from pynbodyext.calculate.bins.statistics import weighted_percentiles

n = 2**53
assert weighted_percentiles([0, 10, 20], [n, n, 1], 50, method="inverted_cdf") == 10
```

The baseline returns 0. A single HDF5 field accepts rows with different units or hidden masks. A mask promotes distinct 64-bit integers to one float. The sum of [1e16, 1, -1e16, 1] varies between 0 and 1 with chunk size.

## Acceptance criteria

- [x] Keep the existing exact corner, real thin layer, cell-centre and camera ownership rules. Check half-open transfer windows and scientific integrals independently.
- [x] Combine missing value and weight masks before validation and selection. Keep legacy interpolation distinct from inverse CDF. Use the represented weights to resolve ambiguous jumps.
- [x] Reject nested units and masks before opening an eager output or accepting a streamed block. Keep the completion marker and create-only policy.
- [x] Preserve neighbouring integer labels and invalidity in HDF5, reject unrepresentable FITS labels before creation and keep floating masks and units.
- [x] Preserve compensated sums through chunks for sums, means and nonuniform integrals, including cropped reads and nonfinite data.

## Design and verification

Use existing owners. No new rendering or statistical estimator, native architecture, dependencies or migration. Replay the report, run focused and full tests, verify stored and current signatures, generated catalogues and paired documentation.

## Outcome

The three geometric controls remained correct. Both Python and native coefficient evaluation now exclude 0.1 kpc from a window ending at 100 pc, while its preceding float stays inside. The surface density remains 1 Msol/kpc².

Masked input leaves the equal-weight legacy median at 5 and inverse CDF at 0. Weights [2⁵³, 2⁵³, 1] select 10. The existing equal-subdivision convention applies at a single coordinate. Independent positions and unequal weights retain the positive tail. Advance the affected calculator classes together across configurations, including default containment and interpolated wind speeds. Pre-release keys have no compatibility guarantee. The [decision](../../adr/0104-sampling-quantiles-and-field-precision.md) lists the revised addresses.

A nested field fails before an eager write or leaves an incomplete stream. HDF5 preserves adjacent signed and unsigned labels and returns a masked array where NaN would round valid integers. FITS rejects those labels before file creation. For the cancellation example all four block lengths return 2. See the [handoff](handoff.md) for tests and limits.

## Integration

Merged in [#199](https://github.com/wx-ys/pynbody-extras/pull/199) at `f30c1394`. The transfer and quantile tests retain short sampled segments and the support of weighted percentiles. See the [integrated checks](../../design/measurement-replay.md).
