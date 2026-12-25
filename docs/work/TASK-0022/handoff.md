## 2026-12-25 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-25 — Review of 604608e and implementation

- Read the design of TASK-0020 and TASK-0021 and recorded the snapshot, unit and validation decisions in [ADR-064](../../adr/0064-recipe-snapshots.md).
- P0. Six failing snapshot tests reproduced shared mutable exports, nested mutation and changed transforms. Four SQLite checks demonstrated wrong-key reads or writes. A warm lookup now measures 10 Msol for mass and 18 kpc for x in either column order. Existing Study tests edit exports and verify that the signature rejects the original mutation. The registration race test is unchanged.
- P0. Image tests first reproduced relabelling without conversion, mixed-unit loss, float32 overflow, inconsistent finite samples and nonfinite interpolation between opposite extremes. Inherited axes now convert along with their extent. Standalone scalar and singleton-array filter thresholds agree with strings. Empty samples, weight rules, discrete ranks and the two percentile conventions retain their own contracts.
- P1. A cold signature visited one hook 32 times. The shared result keeps all 32 diagnostic paths and expires at the end of the operation. Registered queries reuse named dependencies inside one traversal. Tests also cover stale versions, malformed settings, replacement inside a callback, custom parsers and retained SPH views.
- P2. An eight-output index hashed the same recipe ten times. Two equivalent inputs could be loaded or checked again in one transaction. The index now calculates its hash once. Preserve verification across loaders and separate transactions. Directly returned ORM runs expose the same loaded attributes and relationships as a fresh lookup.
- P3. Replay of a two-leaf expression built three extra snapshots. A light batch wrote a root value only to retrieve it immediately. Both regressions are covered along with child caching and full diagnostics. A single implementation now decodes nested values. A bin service owns per-bin application without a duplicate state holder.
- Additional negative tests caught an invalid weighted minimum being checked after an earlier query and two lower-level StatPipeline methods accepting unsupported weights. Direct and grouped calls now check once at the public boundary. The 46 targeted cases passed after the corrections.
- Verification used independent Python processes in the base and branch checkout. With NumPy seed 604608, 4,000 particles across an 8 by 5 grid matched a transposed weighted histogram in kg with edges in pc. Checked 192 quantile outputs against rational interpolation for finite float32 and float64 inputs up to their largest representable magnitudes. Nine recipes including centring, filtered and shared nodes, bins and image measurements retained both JSON forms, hashes and cache keys and replayed successfully.
- All 741 export records, 1,438 resolved import paths and 1,371 inspectable callable parameter lists agreed. No eager import cycles. The paired specifications give the per-operation counts and source metrics.

## 2026-12-25 — Windows validation

- Preflight covered unsupported weights on direct and grouped calls before reading other columns. After those regressions were added, the final fast suite passed 7,317 tests with 71 deselected. The unfiltered run passed 7,407 tests, including data-backed and native cases, SQLite and a freshly initialized local PostgreSQL instance. The temporary server shut down after testing.
- The 13 warnings cover the SQLite WAL advisory, an empty selection and an upstream angular momentum deprecation. No other operating systems were tested. No user data were rewritten.
- Distribution metadata, uv lock, Ruff, both mypy modes, paired documentation, the refreshed disclosure catalogue and staged whitespace passed. A separate check of 1,760 methods and property getters also found no parameter name, kind or default changes.
- Commands used the project uv environment with no dependency sync. Ran the Makefile checks individually, then checked the final suites with `python -m pytest -q --tb=short -m "not data and not slow"` and `python -m pytest -q --tb=short --durations=10`.

## 2026-12-25 — Completion in [PR #141](https://github.com/wx-ys/pynbody-extras/pull/141)

Implementation commit 4b5bef2 passed both Windows suites and the repository checks. The closing commit updates only the paired specifications, task metadata, handoff and generated index. Keep the original input when reviewing a suspect archived result.
