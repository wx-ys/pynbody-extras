# ADR-104 · Spatial support, weighted percentiles and field precision

[简体中文](0104-sampling-quantiles-and-field-precision.zh-CN.md) · BUG-0040 · 2027-01-02

## Decision for review

### Geometry and transfer

Preserve the existing exact corner refinement, positive-weight sampling and right-cell ownership at an internal face. Retain a real thin intersection and missingness along it. Only a uniform medium in the control requires equal forward and reverse intensity. Keep a top-hat response closed below and open above. Convert its physical endpoints before evaluating membership. A unit conversion must preserve a resolved neighbour of the boundary. Linear colour and the scalar scientific integral have separate controls.

### Weighted statistics

A masked value or weight removes the pair before testing its sign or support. Preserve the shifted interpolation curve and the first inclusive inverse-CDF crossing of [ADR-054](0054-weighted-query-contract.md). Retain fast cumulative search. Resolve ambiguous jumps against the original integer or binary floating weights without first rounding either partial sum. Preserve the established subdivision convention for a single atom. Equal floating shares at the same coordinate represent one parent when multiplication gives a finite mass and division reproduces every share. This recovers ten equal shares of 0.1 as one. Unequal shares, distinct coordinates and integer inputs retain their individual weights. Sample membership and segment lengths must be known.

### HDF5 and FITS

Read units and masks before coercing arrays. Reject metadata on individual entries of an eager field before file creation. Validate streamed blocks before use. A failed producer must leave a product marked incomplete. Preserve the separate HDF5 mask and the exact supported integers if inserting NaN would round them. Do not use the masked payload as an observation. The existing FITS image format is float64. Reject unsupported valid integer values before opening a file. Ordinary missing floating values still use NaN. Existing files remain readable. A previously lost bit cannot be recovered from the rounded field.

For sums, unweighted means and width-weighted integrals, accumulate a correction for each output through the entire collapsed axis. The storage block size controls I/O. It must not determine the order of arithmetic within one output. Retain the documented propagation of nonfinite samples. This improves cancellation of finite terms within range. It does not make arbitrary products or sums exactly representable.

### Reproducibility

Keep the current format and immutable saved receipts. Recompute affected measurements from the source arrays and record the analysis revision for standalone functions. The verification handoff for BUG-0040 records the affected methods and limits.

The following versions separate new evaluations from old addresses. The convention is unchanged. A unit conversion or a last bit of positive weight can change the selected response, sample or downstream scale.

| Recipe | Version | Affected output |
| --- | --- | --- |
| RenderPlan | 2 | Top-hat membership |
| Eager bin query with an inverse CDF | 4 | Discrete percentile |
| ParamContain | 1 | Containment coordinate |
| WindProfile | 4 | Speed percentiles |
| StarFormationHistory | 5 | Formation milestones |
| PotentialExpansion, AdaptiveExpansion | 1 | Automatic half-mass scale |
| StellarKinematics | 2 | Radial extent of harmonic diagnostics |
| SightlineAbsorption | 3 | Percentile channel selection |

During pre-release development the revised class versions apply to all configurations, including interpolated wind speeds, default containment and fixed potential scales. This supersedes the default containment key guarantee in [ADR-062](0062-scientific-consistency.md). Use the ordinary version checks without a migration path or configuration-specific keys for old results. The interpolation and inverse-CDF estimators retain distinct scientific definitions. Rebuild a current recipe from its inputs. A saved result can be inspected by its pinned reference.
