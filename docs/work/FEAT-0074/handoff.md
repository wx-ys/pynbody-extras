## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Packaged analysis catalogue

- State: ready for local human review. User requested local commits only. No issue, push or pull request.
- Base: `9966a3f`. See [ADR-060](../../adr/0060-packaged-disclosure.md), [usage](../../agent/disclosure.md) and [five actions](../../agent/actions.md).
- Implementation: `pynbodyext.disclose` is a lazy root export. The standard-library reader loads the versioned core resource on the first call. Only the development collectors inspect source text, import scientific modules and resolve inheritance. The checkout bar selector now reads API text through the same reader. There is no new calculation, orchestration layer, plugin scan or runtime dependency.
- Scope: 4,055 nodes, including 3,199 audit records, 239 registration entries, 58 guide keys (54 with Chinese versions), and 28 example assets. All 225 names from the public properties table have topic paths. Only the stellar-bar branch has a hand-authored input and goal matrix (10 valid pairs). The 39 exported classes and routines missing authored docstrings are still marked as gaps.
- Red: initial tests failed to import `disclose`, the collectors and the actions guide. The package-data check failed without the resource. Tests also reproduced an inherited method shown on an unrelated receiver, missing subject references, ambiguous framing of required evidence and a broad `bar` search leading to just one Post operation.
- Integration: the first full run reported 5,849 passes and one root import violation. The overlapping fast run also observed a transient syntax error in the build script. Fixed the build script, deferred the root reader via `__getattr__` and recorded its dependency in the import graph. The original acyclic and eager import assertions remain in force. All 29 layer, disclosure and action checks passed on the corrected implementation.
- Artifacts: offline uv builds produced the Windows CPython 3.11 core wheel, core sdist and metadata-only full wheel. `check_installation_artifacts.py pair` confirmed 347 import files in core, 45 native inputs in the sdist, zero import files in full and one matching catalogue. The compressed resource occupies 1,016,394 bytes.
- Isolated verification: installed only the core wheel with `uv pip install --no-index --offline --no-deps --target` into a temporary directory. Python `-I -S` resolved the root, bar requirements, Dehnen window derivative, inherited calls, translated composition example and A2 registry metadata without scientific imports. All 6,513 sections reconstructed exactly from 8,672 pages at 768 characters per page. All 22,905 qualified lookup keys resolved to the intended records in the checkout. The Chinese root response serialized to 574 characters with `json.dumps(..., ensure_ascii=False)`. These counts do not measure agent accuracy or token usage.
- Checks: version synchronization, `uv lock --check`, Ruff, both package mypy checks, mypy with `--explicit-package-bases` on the tooling, `scripts/check_docs.py` and the three catalogue freshness checks passed. Regeneration commands are in the installed guide.
- Environment: uv-managed Python 3.11.15, Windows, native extension, SQLite, Agg, two OpenMP threads, workspace uv cache. Linux, macOS and live PostgreSQL were outside this verification. A catalogue describes shipped defaults. User plugins and later changes require independent checks.
- Verification: the unfiltered rerun passed 5,851 cases in 490.46 s. The fast rerun passed 5,781 cases with 70 deselected in 389.04 s. Both reported 11 existing SQLite WAL warnings and one empty-selection warning. During those runs a separate review reproduced a cross-branch match on a shared method and invalid page sizes. Restricted qualified member search to receivers under the selected branch and rejected non-integer offsets and page sizes. After those fixes all 108 focused checks passed, including the added branch regression. Rebuilt both wheels and the sdist, repeated the isolated section comparison and confirmed that `measure/gas` excludes `DehnenBar.run` while `measure/dynamics` finds `FourierModes.run`.
- Next: review the read-only public contract and bilingual task definitions before expanding curated input matrices to other scientific topics.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 at [`36f0446`](https://github.com/wx-ys/pynbody-extras/commit/36f0446e555ac1fa7acdba14e773c1b0fcfb3285).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) later replaced the route interface.
