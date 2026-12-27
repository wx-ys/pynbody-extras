# TASK-0013 · Simplify measurement queries and share optional native lookups

[简体中文](zh-CN.md) · [Issue #108](https://github.com/wx-ys/pynbody-extras/issues/108) · [Evidence](handoff.md)

## Scope

Review private code, compatibility paths and extension points from measurement to retrieval. Preserve public imports, recipes, column labels, historical interpolation, signed sums, data formats and optional dependencies. Keep the existing layer directions and execution engines.

## Acceptance

- [x] Compare a cold single query with a batch, explicit calls and a warm cache. Handle missing weights consistently on particles and direct rays, retaining rejection of finite negative weights for normalized measurements.
- [x] Have the existing bin query service coordinate batches. Preserve selection scope, output order, grouping and extension hooks. Remove private paths only after checking references and behavioral coverage.
- [x] Use one lazy optional kernel lookup. Exercise missing extensions, older builds and working symbols without hiding execution errors.
- [x] Validate a stored signature once per read while preserving full identity and corruption checks. Cover both memory and SQLite.
- [x] Provide a short entry route for new users and an extension route for experienced users. Distinguish implemented changes from proposals that require review.

## Decision and verification

Follow [ADR-033](../../adr/0033-bin-measurements-and-posts.md) and the [weighted query contract](../../adr/0054-weighted-query-contract.md). Keep validation at each independent trust boundary. Share code locally through existing owners. Avoid a new registry, a new public facade or a process-wide cache. Submit the calculator changes for human review. Run focused regressions, dependency tests, Makefile checks and the full suite.

## Outcome

[PR #109](https://github.com/wx-ys/pynbody-extras/pull/109) merged at `c1e2ccc`. [TASK-0014](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0014/en.md) tracks the four review findings.

| Area | Implemented change | Contract retained |
| --- | --- | --- |
| [Live bins](../../../pynbodyext/calculate/bins/query.py) | The service owns grouping, local selection and shared geometry. The default registry checks availability once per selection on each request. | Original ordering, custom parsers and scopes, density dependencies, cache aliases and replay names. |
| [Result API](../../../pynbodyext/calculate/bins/result.py) | Batch and explicit scalar queries expose the same dimensional types as indexing. The [first example](../../../README.md#your-first-two-bins) works in memory. The [query guide](../../../pynbodyext/calculate/bins/README.md) links to versioned extensions. | Existing spelling, including positional options on `queries.explicit`, remains valid. Vector-valued callbacks can still return general arrays. |
| [Weights](../../../pynbodyext/util/arrays.py) | One predicate checks finite negative weights, respecting the particle selection. | A missing weight such as `-inf` no longer makes the first percentile lookup or a direct ray fail. Finite negatives still raise on normalized queries. Unweighted ray integrals remain independent. |
| [Optional kernels](../../../pynbodyext/util/deps.py) | Shared symbol lookup handles an absent extension and missing features. | Caller-specific precision, output buffers, caching and fallback algorithms stay local. A kernel's own exceptions propagate. |
| [ResultStore](../../../pynbodyext/calculate/store/base.py) | Carry a verified signature with the fetched record for the duration of one read. | Verify the complete payload identity in addition to its key. Each read validates again. Caller-supplied text is parsed separately. Custom records retain their conversion hook. |

The private CSR view had no callers. [Particle access](../../../pynbodyext/calculate/bins/accessors.py) reads the index arrays directly. Removed unused forwarding methods and a private registry alias. The execution engine calls [ValueRecorder](../../../pynbodyext/calculate/runtime/_record.py) directly for caching and recording. The external `summarize_value` entry remains.

## Compatibility decisions

- Retain the deprecated parser, legacy derived decorators, the historical particle percentile estimator and explicit upstream SPH sampling. Their callers or numerical interpretations differ. New code can use [versioned extensions](../../../pynbodyext/calculate/bins/README.md#add-a-measurement-or-postprocessor).
- Keep stored recipe names, SampleTable v1 reads, older field product readers and PPV's input promotion for older binaries. Removing them requires a migration and fixtures from the relevant format.
- A name search alone missed `WrapTransformation._unapply_to_snapshot`. Pynbody invokes this hook on reversal. See [wrapping tests](../../../tests/test_transforms_wrap.py).

## Follow-up decisions

[TASK-0014](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0014/en.md) resolved these four questions in PR #111. The observations below describe the earlier revision.

1. **Selection volume.** [Cuboid.volume](../../../pynbodyext/filters/filt.py) computes its own omitted corners. `Cuboid(-1).volume()` raises `TypeError` and `Cuboid(-1, -2, -3).volume()` returns −48 for a box of volume 48. Reuse the selector defaults and specify reversed bounds with and without a periodic box. Test physical units and selections crossing a boundary before changing reported volumes.
2. **Legacy extension conflicts.** Registering `mass.mean` through `BinNDResult.derived` changes the description while execution still uses the statistic. Decide how to warn or reject collisions during registration without invalidating saved versions. The versioned decorator already rejects dotted names.
3. **Parameter validation.** [Radial validation](https://github.com/wx-ys/pynbody-extras/blob/c1e2ccc5655f245e1fa7f8505570577a205a30d5/pynbodyext/calculate/bins/_radial.py) accepts `np.timedelta64(2, "s")` as an integer. [Events](https://github.com/wx-ys/pynbody-extras/blob/c1e2ccc5655f245e1fa7f8505570577a205a30d5/pynbodyext/properties/events.py) reject it. Move the shared integer predicate below the scientific packages after checking integer coercion, bounds, error text and signatures.
4. **SQL history.** [SQL result listing](../../../pynbodyext/sql/store.py) collects entire rows before extracting references. Measure peak memory on long histories first. Share an ordered iterator only if corruption detection and the same read snapshot hold on both backends.
