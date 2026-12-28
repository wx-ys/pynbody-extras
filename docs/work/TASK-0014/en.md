# TASK-0014 · Align cuboid volumes, extension names, integer checks and SQL history reads

[简体中文](zh-CN.md) · [Issue #110](https://github.com/wx-ys/pynbody-extras/issues/110) · [Evidence](handoff.md)

## Scope

Resolve the four findings from [TASK-0013](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0013/en.md). Keep the selection mask, valid measurement recipes, extension interfaces, reference ordering and persistence format.

## Acceptance

- [x] P0. `Cuboid(-1)` and `Cuboid(-1, -2, -3)` have volumes 8 and 48. Check explicit, unitful, callable and periodic bounds. Reject ambiguous reversed intervals without a box.
- [x] P1. Reject a legacy derived key that would shadow a pipeline or density query. Test both registration orders, atomic failure, non-conflicting legacy names and recipe replay.
- [x] P1. Share integer validation across measurements and bin selectors. Accept Python and NumPy integer counts within bounds. Reject durations, booleans and floats early. Preserve parameter-specific diagnostics and valid signatures.
- [x] P2. Bound the number of payloads buffered for current and historical SQL references. Preserve one ordered read, typed keys and corruption detection on both backends. Measure peak memory for a long history.

## Decision and verification

Follow [ADR-033](../../adr/0033-bin-measurements-and-posts.md). Resolve name conflicts at registration against the existing grammar, without changing parser precedence or stored identifiers. Keep scalar validation below the calculation and properties layers. Use a single ordered SQL cursor and validate each record before discarding its payload. A metadata-only projection cannot check the stored record against its key. Submit calculation changes for human review.

Run focused regressions before and after the changes, then the Makefile checks and full suite. Record the backend, workload and limits of measurements in the handoff.

## Outcome

[PR #111](https://github.com/wx-ys/pynbody-extras/pull/111) merged at `32fadd6`.

| Area | Result | Compatibility |
| --- | --- | --- |
| [Cuboid bounds](../../../pynbodyext/filters/README.md#cuboid-bounds-and-volume) | `c559de8` resolves the same defaults and single periodic wrap as the mask. Convert the endpoints of each detached axis together. | Geometric volume includes repeated images for widths larger than one period. Recheck the private pynbody boundary helper on upgrades. |
| [Extension registration](../../../pynbodyext/calculate/bins/README.md#add-a-measurement-or-postprocessor) | `6a1fb10` preflights changes against existing queries and legacy dotted keys in each affected registry. | Conflicts raise `ValueError`, including direct duplicate registration of `density` which previously raised `KeyError`. Custom matchers should refer to `cls` during class creation. |
| [Counts and indices](../../../pynbodyext/util/_integers.py) | `a78cdb3` shares scalar checks and unifies flat and per-axis bin selection. Recipe validators retain stored scalar types. | Negative indices, slices and Boolean masks remain supported. Mixed Boolean and integer index lists are rejected. |
| [SQL references](../../../pynbodyext/sql/store.py) | `59b8119` validates an ordered cursor in one snapshot. For PostgreSQL, a caller's autocommit engine uses a transaction for this read only. | Same schema, order and typed identities. Each payload is still read for integrity and the returned list grows with the number of references. |

For 256 versions with 256 KiB each, peak traced Python allocations fell from about 65 MiB to 0.655 MiB on SQLite and 2.412 MiB on PostgreSQL. See the [measurement procedure and limitations](handoff.md#history-memory-check).
