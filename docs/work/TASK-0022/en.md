# TASK-0022 · Unify recipe identity, query preparation and numerical rules

[简体中文](zh-CN.md) · [PR #141](https://github.com/wx-ys/pynbody-extras/pull/141) · [ADR-064](../../adr/0064-recipe-snapshots.md) · [Evidence](handoff.md)

## Reproduction

In 604608e, editing a dictionary exported by a mass calculator could redirect a lookup to 18 kpc instead of 10 solar masses. Changing a centring aperture from 3 to 15 kpc left replay 8 kpc away. Changing labels could lose physical conversions. For a ten-level diamond, a cached query visited definitions 3,071 times.

## Acceptance criteria

- [x] P0. Isolate signature data, include transform settings, preserve masks and physical conversions and make finite unweighted percentiles safe.
- [x] P1. Share the preparation of derived fields, statistics and calculator signatures within each operation. Keep replay, plug-ins and live mutation checks.
- [x] P2. Reuse prepared database objects, recipe keys, panel conversions and component checks within their valid lifetime. Keep transaction and callback boundaries.
- [x] P3. Remove redundant execution paths and forwarding. Measure production changes, complexity and invocation counts. Check public exports, bilingual guides, historical data and the complete Windows suite.

## Measurements against 604608e

We compared the same 367 Python modules under `pynbodyext/`. The 35 edited modules account for 688 additions and 825 deletions. Tests, Markdown and generated catalogues are separate. The count of code lines excludes blank lines, comments, docstrings and imports. Branch sites count conditionals, conditional expressions, loops, exception handlers, comprehension iterations and match cases. These are source counts, independent of run time.

| Production measure | Before | After | Change |
| --- | ---: | ---: | ---: |
| Python lines | 110,176 | 110,039 | −137 |
| Code lines | 53,634 | 53,548 | −86 |
| Statements excluding imports and docstrings | 39,964 | 39,939 | −25 |
| Branch sites | 10,561 | 10,558 | −3 |
| Call sites | 30,657 | 30,609 | −48 |
| Functions and methods | 4,515 | 4,514 | −1 |

Branch counts changed little. The largest gain is avoiding repeated traversal. The runtime engine lost 77 lines. The signature container now protects nested values. The small amount of extra query code lets a batch reject invalid weights before reading any particles and still protects direct calls to `StatPipeline`.

| Calls in one operation on synthetic inputs | Before | After |
| --- | ---: | ---: |
| First signature, 32 aliases of one expression, custom payload hook | 32 | 1 |
| Same case, special node dispatch | 97 | 4 |
| Centring with a spherical filter, transform state checks | 6 | 2 |
| Eight shared levels, definitions on first typed lookup | 2,281 | 18 |
| Same query from cache | 767 | 1 |
| Ten shared levels from cache | 3,071 | 1 |
| Custom mean over 16 nonempty bins, parsing / weight capability checks | 2 / 18 | 1 / 1 |
| Independent calculator hook checks for 16 bins, including the outer lookup | 17 | 17 |
| Warm manual Study, four inputs and eight outputs, root signature encodings / node encodings including roots | 22 / 198 | 13 / 117 |
| First refresh of a 32-output Pipeline, signature hashes across the whole operation | 44 | 9 |
| Four-input, one-column SQLite Study, refresh / automatic SELECTs | 141 / 103 | 137 / 99 |
| One image on two panels, conversions / edge resolutions in a partition | 2 / 4 | 1 / 1 |
| Three vector components, alignment checks | 4 | 3 |

Each diamond level contains two derived fields that depend on the preceding pair, starting from `mass.sum`. The cached lookup validates the requested version and settings. Replacing a dependency invalidates results, including on an existing SPH view. Repeated per-bin callbacks can change live inputs, so the next invocation checks again. SQL counts come from SQLAlchemy events on temporary SQLite data. The refresh and automatic cases still use 81 and 50 transactions respectively. No timing or PostgreSQL speedup is implied.

## Outcome

The signature and the result key now describe the same computation. Edit a detached `as_dict()` copy and build a new transform for a different aperture. Existing physical quantities are converted to compatible target units. Bare inputs can still receive labels. Suspect historical measurements should be recomputed from the original input. No archive was rewritten.

All 1,438 export paths resolved. Parameter names, kinds and defaults were unchanged on 1,371 inspectable callable paths and 1,760 methods or property getters. Nine historical recipes retained both JSON forms and their hashes. Independent checks covered 192 percentile results and 4,000 particles in 40 image pixels. On Windows, 7,317 fast tests and 7,407 full tests passed, including the data, native, SQLite and PostgreSQL cases in the full run. See the [verification record](handoff.md) for the 13 warnings and platform limits.
