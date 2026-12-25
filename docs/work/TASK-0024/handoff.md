## 2026-12-25 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-25 — Host discovery and calculator ownership

- Recorded the approved split in ADR-066 before migration. The five initial cold-process probes failed on bc1a0cb. The first set of ownership probes also had 19 failing cases. A later collision probe demonstrated that an unimported calculator could lose its portable name to a foreign class.
- Moved the remaining 61 particle and 20 single-source calculators. Isolated conversions by operation ID, installed host-specific lookups and field operations, and narrowed the inputs to 156 built-in columns. Existing count and structural recipes work even with an unrelated failing provider.
- Changed discovery expectations for new independent calculators in accordance with ADR-066. Retargeted private monkeypatches and ownership assertions to the implementation modules. Retained the historical public import, numerical and identity tests.
- Checked archived keys in fresh processes for both revisions. All nine produced identical keys, digests and restored JSON across versions. Comparing the direct constructor output with its reconstructed JSON can change numeric spelling on both revisions. Parsed data were equal.
- A release check exposed duplicate inventory entries for compatibility shims. The initial fix excluded the shims from the collector and failed the inventory coverage test. Retain every file in the collector and collapse redirects only in the packaged catalogue. Focused disclosure and collision tests passed after both fixes.
- Independent cold-import review found two further regressions. A PPV spectrum and standalone helpers were routed through legacy modules importing unrelated measurements. A module failing after registration left a class that was usable on the next replay. Both probes failed before the corrections. The release generator now follows direct re-exports and replay requires successful initialization of the trusted owner on each lookup.

## 2026-12-25 — Windows verification

- Passed the Makefile equivalents in the project environment for distribution metadata, lockfile, Ruff, mypy on 563 source files, the independent typing fixture without the plugin, documentation checks and release catalogue freshness. The scientific registry inventory matches bc1a0cb.
- Built the Windows CPython 3.11 source distribution and OpenMP wheel offline. Compared 619 modules, stubs and resources with the source and the isolated install. Verified the 61 explicit modules, 25 host modules, 123 class routes and nine record names. All 47 installed-wheel tests passed. No cross-platform build was performed.
- Rechecked the legacy comparisons after the final corrections. All 84 focused import, discovery and historical module cases passed. The final fast command `python -m pytest -m "not data and not slow"` passed 7,458 with 71 deselected in 513.56 seconds.
- The final unfiltered command `python -m pytest -q -rs --durations=8 --tb=short` passed 7,529 in 611.30 seconds with zero skips. It includes data-backed, native, SQLite and PostgreSQL tests. Each disposable loopback server was stopped by the test harness. The 13 warnings concern the SQLite WAL advisory, an empty particle selection and upstream angular momentum deprecation.
- The release hook caught nondeterministic ordering of compatibility aliases. Fixed the build script and regenerated with two hash seeds. Both outputs match the catalogue tested in the suite and wheel byte for byte. Repeated the 72 disclosure and historical module checks successfully.

## 2026-12-25 — Completion in [PR #143](https://github.com/wx-ys/pynbody-extras/pull/143)

Implementation commit c59c127 passed all checks. After a parallel mypy hook encountered an internal assertion, a fresh cache and serial execution passed the full hook set. The closing commit records completion and regenerates the work index. For future additions follow the [host and calculator guide](../../../pynbodyext/extensions/README.md).
