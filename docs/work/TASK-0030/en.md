# TASK-0030 · Correct scientific results and consolidate audited code

[简体中文](zh-CN.md) · [Decision](../../adr/0070-audit-correctness.md)

## Goal

Implement P0–P3 from the maintainer's audit of 4af5846. A transient snapshot
with mass 9 returned a cached 4, two filtered terms evaluating to 4 and 6
summed to 18, and changing only radial units changed circular speed by 1000.
Protect scientific meaning even when stronger validation requires more code.

## Acceptance criteria

- [x] P0. Establish failing tests and independent references for the reported defects before repairs. Check identity, scope, units, numerical boundaries, state rollback and native parity.
- [x] P1. Replace self-comparisons, vacuous assertions and order-dependent fixtures. Preserve the protected scientific checks from TASK-0029.
- [x] P2. Apply verified direct cuts. Retain public, registered, externally referenced and independently useful code.
- [x] P3. Consolidate repeated logic where contracts match. Account for changes by audit group. Treat line savings as estimates.
- [x] Run the repository checks, rebuilt native tests and unfiltered suite. Record exceptions and submit for review.

## Test plan

Use the managed environment, synthetic inputs with known results and data-backed
comparisons. Check both orders of isolated registrations. Recheck distribution
metadata, offline disclosure, import boundaries and bilingual guides.

## Audit coverage

[The group ledger](audit.csv) maps 577 finding IDs to 543 non-overlapping
review groups. Locations and risk describe the original tree at
`4af5846272038178ea4fed0e4037569b29fee4ce`. Each row has one primary phase.
P0 includes 178 defect groups, including errors in test oracles, scripts
and packaging. P1 includes 82 checks and fixtures, P2 covers 54 direct
cuts and P3 covers 153 shared implementations and related improvements.

Of 75 proposed direct removals, 74 were applied. The unpinned-reference
test now calls `dataclasses.replace` (T2-20). All 161 consolidation groups
are covered, plus 53 changes which had no predicted line savings.
These totals include the P1 changes. The original estimate of 1,685
lines excludes repairs, new tests and documentation.

The 66 retention decisions still apply. One deferred predicate (P5-05)
disappeared when P5-17 fixed physical scalar handling. Five other
proposals remain deferred. Four policy questions remain open. They
concern dynamic values nested in containers (P6-14), duplicate identity
JSON keys (T4-05), portable long physical axes (P10-09) and the intended
alpha convention for a crossfade (P14-17).

## Regression evidence

The following tests failed on their respective pre-fix paths. Several
boundary cases were added during independent review. The final suite
includes both the original and the additional cases.

| Area | Failing observation | Verification |
| --- | --- | --- |
| Evaluation | Transient identities collided. Flattening lost a child selection. A failed record could leave a cache entry. | [Composition](../../../tests/test_calculator_composition.py), [runtime](../../../tests/test_runtime_fidelity.py) and [stores](../../../tests/test_store_fidelity.py) |
| Bins and measurements | A density stayed stale after replacing its axis measure. A unit conversion changed circular speed. Typed writes kept incompatible grids. | [Geometry](../../../tests/test_bin_geometry_integrity.py), [measurements](../../../tests/test_measurement_invariants.py) and [kernel precision](../../../tests/test_kernel_precision.py) |
| Catalogue statistics | A distant weight of 1e200 erased a pair of unit weights. Percentiles lost low values. A masked row changed integer ranks. | [Analytic catalogue cases](../../../tests/test_catalogue_edges.py) require directed weight 2, red fraction 0.5 and unordered weight 1. |
| Gravity and imaging | A target contributed to its own accepted cell. Adjacent representable faces lost a unit integral. Extreme weights changed other pixels. | [Gravity](../../../tests/test_native_gravity_boundaries.py), [rays](../../../tests/test_grid_rays.py) and [projections](../../../tests/test_projection_extremes.py) |
| Mutation and publication | A large periodic shift destroyed positions. Unconfirmed results could be read. Partial archive writes lost edits. | [Wrapping](../../../tests/test_util_contracts.py), [database](../../../tests/test_database.py) and [archive](../../../tests/test_docs_work_items.py) |

The original native tests failed four checks for bounded subdivision and
mass validation. The exact coincidence stress test ran after the guard
was in place to avoid crashing the old process. The tensor member walk
was reviewed statically. With the rebuilt MSVC extension, all 56 seeded
comparison arrays agreed bit for bit for the ordinary reference cases.
This comparison covers one platform and a fixed set of inputs.

Fault injection exposed ineffective tests for weighting, solver options,
scope propagation, empty images and short writes. Temporary fault
injections were removed. A cold registration-order failure and 18
leaking tests were reproduced. The isolation check subsequently found
zero leaks. A 6.4 MB array required about 6.4 MB of additional peak
allocation during detachment after the change, down from about 12.8 MB.

## Use and review

Recompute affected results from the original inputs in a fresh store.
Saved values are not automatically migrated. Explicit stable identities
remain supported. Attach measurement selections to individual transforms.
Use Boolean filter composition and aligned grids for typed writes. Image
convolutions that change shape require the array API.

Very large or small raw pair weights can exceed float64 range even
when a ratio is representable. The extreme-weight path forms the ratio
before converting totals back to float64. Unequal ray lengths can still
reach floating-point limits. See [ADR-070](../../adr/0070-audit-correctness.md)
for the changes requiring human review.

## Additional checks on the installed wheels

The core-only and full installations both loaded the native extension
and the offline catalogue. Both included the plotting style, which was
loaded in the full environment. The isolated core check
ran without SQLAlchemy. The paired artifact check found 481 import
files in the core wheel, zero in the full wheel, no overlapping files
and all 46 native inputs in the source distribution.

- With seed 34703, 80 periodic catalogues of 11 objects spanned ordinary
  and extreme weights. Enumerating all pairs with exact rational weights
  agreed on 320 shell counts and correlation estimates, plus 2,880 full
  and leave-one-cell-out red fractions, including empty denominators.
- With seed 9065, ten 37-body samples and multipole orders 0, 2, 3, 4
  and 5 matched direct sums for potential and acceleration at an opening
  angle of 1e-9. The largest absolute difference divided by one plus the
  absolute reference value was below 6.2e-15. This checks the limit of a
  fully opened tree. Approximate opening angles have a separate error budget.
- All 36 integrals across six axis permutations, three axes and both
  directions matched a direct sum of cell lengths times field values.

Against the baseline, 196 package Python and production C++ files changed
by +1,784 and −2,412 lines, a net reduction of 628. The C++ test,
Python tests, scripts, examples, generated resources and documentation
are outside this measurement.

## Verification

Two unfiltered Windows runs passed all 7,785 tests with zero skips.
The final run at `cfec384` covered 7,714 regular, 66 data-backed and
five slow cases. Of 13 warnings, 11 came from the SQLite 3.50.4 WAL
version check. The other two concerned an empty particle selection
and a deprecated pynbody function. Distribution and lock checks, Ruff,
both mypy checks, documentation and the offline catalogue passed.
Cross-platform CI and PostgreSQL are checked separately on GitHub.

## Outcome

[PR #149](https://github.com/wx-ys/pynbody-extras/pull/149) implements P0–P3.
All seven [standard jobs](https://github.com/wx-ys/pynbody-extras/actions/runs/51928143909)
passed on `0f00a1f`, covering core installations and compatibility on Windows,
macOS and Ubuntu, plus PostgreSQL. The four policy questions in the
[ledger](audit.csv) remain open for separate decisions.
