## 2026-12-25 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-25 — Windows, TASK-0021 implementation

- Started from 7513b1e on codex/simplify-science. The four audit priorities define the scope. ADR-063 records the decisions. The existing calculator, storage and extension layers remain in place.
- P0. Before the fixes the order of the sample columns changed the outcome. A modified filter or measurement could return cached grid values and previously registered members. One ORM invocation could register revision 1 and store revision 2. New tests exercise both lookup orders, typed history, custom identity and progress callbacks, view ancestry, partial inputs, loading and receipt reads.
- P1. The new cases first reproduced different units for a child and its model, retained densities on direct SPH views, lost units, revealed mask values and dropped large finite pixels. The regression tests now include inherited measures, alias precedence, true overflow, conflicting epochs and explicit conversions. An existing transform registration polluted a later pickle test in reverse order on main. The test isolates its temporary registry without changing the assertions.
- P2. The SQLite trace shows one full immutable version read instead of two. A one-cell live Study refresh or manual invocation went from five signature checks to three and three load preparations to two. The checks around actual loading remain. The graph walk counts distinct nodes for progress. Two images now use one selection, two final panels and one container. Report aliases share all four builders.
- P3. All 33 consumers of shared particle field functions use the defining module. Imports into the radial and gas helpers fell from 45 to 27. The model supplies internal particle assignment and scope data. Public grid attributes, direct query helpers and compatibility aliases remain available.
- Cross-check. The inventory preserved all 741 export records and 1,438 import paths. All paths resolved in separate processes on the base and branch. The 1,371 inspectable callable paths kept the same parameter names, kinds and defaults. Both trees have zero eager import cycles and three groups involving local imports.
- Independent numerical check. With NumPy seed 7513, 1,600 particles and six radial bins, histogram masses divided by analytic lengths, annulus areas and shell volumes matched the root, stars and dark matter in pc, kpc and Mpc. The maximum relative density difference over 27 comparisons was 8.33e-15. A fresh two-column sample in either order measured 10 Msol and 18 kpc.
- The first suite overlapped source and catalogue generation. It saw mismatched imports and an obsolete index. The first fast run caught a two-sentence method summary. Rebuilt the catalogue and repeated the suites without further source changes.
- Ruff, both mypy modes, distribution metadata, uv lock, documentation, disclosure freshness and git diff --check passed. On Windows, 7,267 fast tests and 7,357 full tests passed. The full run included SQLite, a temporary PostgreSQL instance, native extensions and data-backed tests. The 13 warnings cover the SQLite WAL advisory, empty selections and an upstream angular momentum deprecation. Linux and macOS were not exercised.
- Next step is the PR review and merge. No user database or archived result was rewritten.

## 2026-12-25 — Completion in [PR #140](https://github.com/wx-ys/pynbody-extras/pull/140)

The implementation commit cf73999 passed the full Windows suite, both typing checks, lint, documentation and disclosure verification. The closing commit updates only the paired specifications, status, handoff and generated index. Recompute any suspect historical measurement from the original snapshot.
