## 2026-12-28 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-28 — baseline

- State: in-progress
- Done: traced ingestion, family views, HDFArrayLoader, BulkReader and SimSnap dependencies at locked pynbody 2.8.0. Recorded 34 streaming comparisons across a public AREPO box and ten zoom outputs.
- Next: exercise the extension through the native loader, copy-on-access, filtered calculators and a reopened store.
- Commands: uv sync --locked --all-packages --all-extras, locate.py iter_arepo_particles and FamilyFilter, focused pytest (136 baseline and 174 science passes).
- Failing test: a standalone derived mass on a gas-only SimSnap raised on family mutation. Copying a warmed array into a native fork silently lost derivation. Raw CGS mass conversion differs from the established rounded AREPO reference.
- Blockers: none.
- Files: snapshot, particle and gas contracts.
- Env: isolated Windows worktree, Python 3.11.15 and two computational threads.

## 2026-12-28 — implementation and integration

- State: in-progress
- Done: added checked native loading, shared schema and field selection, scoped gas recipes, single-source kernels, guarded views, fork isolation and named replay. Audited remaining file formats and unit boundaries in ADR-080. Compared 299 field streams against main, sampled phase space and checked every material ID. Verified gas budgets, AGORA and five cached TNG50-1 subhalos. Added a portable repeated-open check and excluded two leaking h5py releases.
- Next: finish the complete release checks, submit the independent PR and record the review link.
- Commands: run the Makefile equivalents with uv run --no-sync python, the snapshot_io.py benchmark with --all-ids, --physical-first and --repeat-opens separately, and the locked installation probes. The previous h5py 3.15.1 configuration passed 9,238 tests before the unit-basis regression cases were added.
- Failing test: reproduced ID truncation on family promotion, loss of warmed dependencies on copies, failure after partially filling an HDF destination, stale optional inputs and invalid deletion on sliced writes. The targeted regressions now pass. Early integration exposed an example field alias, unfinished documentation and a Windows sandbox denial for a local Git shallow clone. Fixed the alias and docs, then used the ordinary Windows test process for that clone.
- Blockers: none for implementation. The proposed reader and import decision awaits human review.
- Files: snapshots, products, particle helpers, gas kernels and calculators, cache and identity, examples, benchmarks, packaging, bilingual guides, tests and generated disclosure.
- Env: isolated Windows environments use CPython 3.11.15 with native kernels and 3.14.7 without them. Pynbody 2.8.0 and NumPy 2.3.5 stayed fixed during the h5py comparison.
