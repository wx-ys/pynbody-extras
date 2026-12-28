# TASK-0031 · Validate identities, preserve axis replay and define blending and parameter contracts

[简体中文](zh-CN.md) · [Audit ledger](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0030/audit.csv)

## Goal

Resolve the four questions left open by TASK-0030 on `afa136d`. The maintainer
requested regression tests before changing the first three behaviors and
a contract test for the existing fourth behavior.

## Acceptance criteria

- [x] P0 · T4-05. Reject repeated JSON member names at every level of a snapshot identity configuration. Preserve the rules for repeated path bindings in the entries array.
- [x] P1 · P10-09. Keep long numeric apertures, radial edges and temperature cuts reconstructible, with their physical units and original values. Preserve short-array recipe keys and the general inline limit.
- [x] P2 · P14-17. Interpolate display layers using premultiplied alpha. Check opaque, partially transparent and missing pixels, exchanging layers, and both mask endpoints.
- [x] P3 · P6-14. Keep ordinary dynamic parameters evaluated only at the top level. Show how nested objects affect dependencies and signatures while passing through the default resolver unchanged.
- [x] Validate the managed environment, run all tests including data and slow cases, and submit for review.

## Test plan

Use conflicting members in a single JSON object, compare 16 and 17 float64
values around the 128-byte inline threshold, and mix opaque white and black
with weight 0.5. For dynamic parameters, compare a calculator passed directly
with the same calculator inside a container. Check that discovery does not
execute a nested callable. Rebuild the English offline catalogue after changing
the paired guides and public documentation.

## Reproduction and decisions

| Item | Observed before the fix | Required result |
| --- | --- | --- |
| P0 | A later JSON field silently overrode an earlier one in the configuration, path entry or nested identity. Four regressions failed. | [Reject duplicate fields](../../../pynbodyext/calculate/runtime/README.md) before building a dictionary, even for identical values. Separate entries can still agree on a binding. |
| P1 | Editing an input array could change a signed calculation. A 17-element float64 array lost the values needed for a portable recipe. Nine regressions failed. | Capture the three axes at construction. Preserve the general 128-byte limit, the short keys and the snapshot context for unit conversion. |
| P2 | Mixing opaque white and black equally gave RGB channels of 2/3 and alpha 0.75. Four regressions failed. | [Crossfade](../../../pynbodyext/plot/image/REFERENCE.md#display-and-colour) to grey 0.5 with alpha 1. Existing figures can change in the transition band. The scalar maps and other blend functions are unchanged. |
| P3 | A directly supplied calculator ran. The same object in a container remained a recipe. | Keep [top-level resolution](../../../pynbodyext/calculate/README.md#pass-a-value-or-a-recipe-to-a-calculator). Two tests cover discovery, signatures, replay and callable invocation without changing the resolver. |

During review of P1, two more tests caught a precision error in the first
fix. Extending a float32 array from 32 to 33 values moved a 1 kpc aperture
to 0.9999999776482582 kpc and changed the first two shell counts from
`[1, 1]` to `[2, 0]` in a separate example. Preserving the unit-bearing
scalar dtype through conversion keeps the boundary and membership fixed.

The change applies to `ProjectedKinematics.apertures` and the
`radial_edges` and `temperature_cuts` of `SpectroscopicTemperature`.
Long keys now grow with the number of boundaries. Rebuild a digest-only
recipe from the original axis values if replay is needed. The digest alone
cannot recover them.

## Independent checks

- All 12 short keys matched the baseline across the three axes and four
  input forms (array, unit-bearing array, list and tuple).
- With seed 3109, 20 gas samples of 95 particles included exact boundaries,
  float32 and float64, lengths 16, 17, 32, 33 and 51, and distances in
  Mpc or `pc a h^-1` with `a=0.5` and `h=0.25`. After changing the input
  arrays, both the original and replayed recipes matched array-wide unit
  conversion and counts from right-sided bisection exactly in all 40 runs.
  Temperatures matched sums computed with `math.fsum` using weights
  `ne² (mass / rho) T^(-0.75)` at `rtol=2e-13` and `atol=0`.
- For 1,024 RGBA mixtures with seed 743, the crossfade agreed with an
  independent calculation using rational arithmetic.

## Verification plan for review

The Windows suite collects 7,811 tests. The fast run covers 7,740 of them.
The unfiltered run also exercises 66 data-backed cases and five slow cases.
Compare the test report with that inventory, including failures and skips.
Check the installed core without SQLAlchemy, the full distribution and the
offline catalogue. Record the results in the pull request and close the
checklist at integration.

## Outcome

[PR #150](https://github.com/wx-ys/pynbody-extras/pull/150) resolves all four
questions. The unfiltered Windows run passed all 7,811 tests with no skips.
The installed core and full distributions loaded the native extension and
offline catalogue. An independent check of 1,192 apertures matched the
converted radii and covered areas exactly. Both λ_R and V/σ agreed with
direct sums at a relative tolerance of 2e-13.

All seven [standard CI jobs](https://github.com/wx-ys/pynbody-extras/actions/runs/51932547261)
passed on `5cf6d95`, covering Windows, macOS, Ubuntu and PostgreSQL.
The closing commit updates only the work item and its index.
