## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Package-wide scientific documentation

- Ready for local review on `codex/agent-api-audit`, based on `a469ada`. The user requested local commits only. No external issue, push or pull request.
- The five action choices keep their existing order. [Topic records](../../agent/topics.json) attach a representative public entry, required inputs and a validity check to each of the 68 families and eight supporting branches. The installed reader resolves five sections against the same API text, with the source heading and fallback language. The seven [workflows](../../agent/workflows.md) each combine multiple operations on synthetic data. English and Chinese code blocks match.
- Batches covered dynamics and gas, catalogues and histories, observation and fields, statistics and products, then calculation, rendering, persistence, runtime and diagnostic APIs. The [audit](../../agent/audit.md) counts 675 distinct exported classes and routines. All have multiline documentation and worked examples. This closes 39 missing and 242 one-line entries. There are 225 names on the properties index, including re-exports. Each names an output contract, example and compatible operations.
- The red tests identified missing family links, absent descriptions, undocumented fields, missing or skipped examples and incomplete standalone imports. The tests now exercise signatures, physical values and units, example results, workflow language pairing, and the source of paginated sections. Documentation-only changes leave scientific calculations unchanged. An AST comparison excluded docstrings and the former empty pass in the SQLAlchemy base class.
- Scope limits remain explicit. Only stellar bars have a full input-by-goal matrix. Family guidance does not decide whether data meet scientific requirements. Some individual API examples require the inputs named in their text. Read the standalone workflow for a complete synthetic calculation. Class coverage does not imply complete documentation of all 1,739 members, 350 candidates or 38 unlisted definitions.
- Reproduce the audit and build in the order listed in the [reader guide](../../agent/disclosure.md). Verification uses the uv-managed Windows Python 3.11 environment, native extension, SQLite, Agg and two OpenMP threads. No new dependency. Live PostgreSQL, Linux and macOS were outside this run.
- Matched the ordered prompts in every packaged Examples section to successful doctest executions in a local coverage run. The first comparison found 674 of 675 and identified the untested `resolve_dynamic_value` example. Added its active runtime and input fixture, then verified all 675 distinct prompt sequences, with 733 tests passing. These are usage and consistency checks. They cannot establish validity on arbitrary simulations.
- All 22,905 lookup aliases resolved to the expected records. Offline builds of the core wheel, source distribution and full metadata wheel passed the artifact checks. The packaged resource contains 4,056 nodes in 1,188,784 compressed bytes. In a clean temporary installation of the core wheel, Python `-I -S` reconstructed 9,723 sections including linked and translated sections from 12,050 pages of at most 768 characters. The Chinese root response serialized to 574 characters. With scientific dependencies enabled, all seven workflows ran using the installed package and all 225 property names resolved.
- Version synchronization, lockfile, Ruff, both package type checks, tooling type checks, API inventory, registry, packaged documentation and bilingual work checks passed.
- The unfiltered suite passed 6,559 tests and the fast suite passed 6,494 with 70 deselected. Collection overlapped the last example batch. Five standalone example checks were added after full collection and one runtime example after fast collection. All six are included in the final 733-test documentation run. The suites reported 13 warnings covering the local SQLite WAL version, an intentionally empty selection and an upstream angular momentum deprecation.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 at [`36f0446`](https://github.com/wx-ys/pynbody-extras/commit/36f0446e555ac1fa7acdba14e773c1b0fcfb3285).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) later replaced the route interface.

## 2026-12-26 · Historical links

- Files: [`docs/agent/topics.json`](https://github.com/wx-ys/pynbody-extras/blob/36f0446e555ac1fa7acdba14e773c1b0fcfb3285/docs/agent/topics.json)
