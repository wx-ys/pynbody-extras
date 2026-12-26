## 2026-12-21 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-21 — Source organization and guide verification

- State: review
- Done: Paired all 16 AGENTS files with Chinese translations, organized the package routes and mapped 217 exported names to 66 measurement modules in seven groups. Checked package ASTs against 61a7cbe after excluding docstrings and export order. No changes to calculator or scientific execution.
- Red: Three guide tests reported missing Chinese routes and files. Four more checks identified missing module introductions and comparison entry points. The two measurement index tests found 48 names missing from each language.
- Green: All 12 guide and benchmark tests passed. The final documentation rerun including work-item tests passed 32 cases. Three standalone examples passed. The three comparison programs reproduced 189 saved output fields exactly, including 79 unit labels, with one timed repeat and the same Gadget input before and after the moves. ASV discovered all four existing gravity benchmarks.
- Commands: Used the Makefile checks directly on Windows without Make. Distribution version sync, uv lock --check, Ruff, both mypy passes, scripts/check_docs.py and git diff --check passed. The full pytest run included the fast, slow and data cases.
- Verification: The initial full run passed 4,213 tests with two setup errors from a denied uv cache lock. All nine installation tests passed with cache access. After the new measurement checks, the full rerun passed 4,217 tests in 196.41 s. Nine existing SQLite WAL warnings and one empty-selection warning remain.
- Files: [Repository map](../../../README.md#repository-map), [examples](../../../examples/README.md), [comparison commands](../../../benchmarks/README.md), [measurements](../../../pynbodyext/properties/README.md).
- Next: Review the new script paths. The append-only FEAT-0031 handoff still contains one historical link to its former script. A new entry there points to examples/compare_galaxies.py. Current guides and specifications use the new paths.
- Env: Windows, Python 3.11.15, pynbody 2.8.0, UTF-8, Agg, two OpenMP threads for pytest. No hosted CI or live PostgreSQL run.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #91](https://github.com/wx-ys/pynbody-extras/pull/91) merged on 2026-12-21 at [`a39852d`](https://github.com/wx-ys/pynbody-extras/commit/a39852dd5835263b87042d513b5d72fda0b3852f).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
