## 2026-12-25 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-25 — P0–P5 implementation and evidence

- Decision recorded in ADR-067 at the maintainer's request. Base 9a6453781ebc0eea3c8200fd7ee395b3e18c661c. Removed relocated Python modules, injected identities, retired compact log variables, statistics wrappers, signature aliases and v1 calculator and sample envelopes. Existing pinned observations remain accessible. No stored data was rewritten.
- Red evidence covered nine failed cold-import and retired-path assertions, interrupted callbacks, explicit overrides, numerical isolation, product imports and surviving signature aliases. Updated retired-path fixtures to verify genuine current ownership, current replay and refusal of unknown names. Updated the visualization key fixture only after confirming that replacing the BinND and Bin1D paths accounts for the entire serialized difference.
- Verified 225 curated properties in order. Rechecked the 98 public functions against the base inventory in fresh processes. All parameter lists matched. Seventy-two resolved without a concrete provider and 26 loaded only their own implementation. All 134 retired properties modules were absent.
- Compared a deterministic 2,048-particle input in separate old and new Python processes. All 40 scientific arrays agreed in dtype, shape, units and bytes. All nine current recipes reconstructed with the same current key. The 164 derived definitions and 31 Post operations matched the old registration metadata. Rebuilding old recipe keys is outside this decision.
- Windows checks used the uv-managed Python 3.11 environment and loopback PostgreSQL alongside SQLite. Ruff, mypy on 463 files, the typing fixture without the plugin, distribution metadata, the uv lockfile, bilingual documentation, import routes and the release inventory passed. The standalone C++ gravity suite passed with MSVC and OpenMP.
- Full suite with data, slow cases, SQLite and temporary PostgreSQL — 7,513 passed, 13 warnings in 723.36 s.
- Fast suite — 7,442 passed, 71 deselected, 13 warnings in 561.64 s. Warnings concerned SQLite WAL, empty snapshots and upstream deprecation.
- Isolated Windows wheel — 66 core tests and 95 additional tests passed. Compared 465 files in the source release, wheel and installation. Verified 563 lazy exports, 14 built-in factory routes and 25 auto-discovered modules in six families.
- Distribution and lock checks, Ruff, mypy with and without the project plugin, bilingual documentation, release catalogue freshness and C++ gravity with MSVC/OpenMP passed.
- Verified under Windows CPython 3.11. Linux and macOS were not exercised. Ready for review and merge.

## 2026-12-25 — Release review

- Implementation ae443e3 passed the repository hooks and was pushed for [PR #144](https://github.com/wx-ys/pynbody-extras/pull/144). The final work-item update records verification and closes TASK-0025 without changing the tested package.
