## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Public API inventory, disclosure contract and bar pilot

- State: review, local delivery only.
- Base: `08388d3`. [ADR-059](../../adr/0059-progressive-disclosure.md) proposes documentation and checkout tooling. No public import, dependency, executor, recipe or scientific algorithm changes.
- Scope: 342 Python modules, 1,252 export paths, 674 distinct exported callables/classes plus module and value/type bindings. Member aliases point at their source. The [audit](../../agent/audit.md) separates candidates and unlisted definitions from exports. Registry records cover built-in bins, Post operations and image views.
- Red: Missing inventory and selector produced 13 failures. The first registry checks failed on missing output. Ten docstring contracts and ten unskipped example checks failed before editing the library. Four walkthrough checks failed without the example. Additional cases caught missing protocol methods, a missing profile route, an incompatible axis accepted for a mapping and a generated example missing its rings plan.
- Green: Rebuilt the inventory and registry, then checked both in clean processes. All 62 focused guide, audit, pilot, import and signature checks passed, including the final image view inventory test. Docstring examples run on eight stars. The independent 32-star check distinguishes the 30 km/s/kpc peak, the 27.276 ± 2.256 km/s/kpc conditional window estimate and the 22.991 km/s/kpc inertia rate. Automatic window selection returns `too_few_particles` for this fixture.
- Scope check: Removing module, class and function docstrings from all five edited package files gave identical ASTs to the base. The ten edited docstrings grew from 3,644 to 19,904 cleaned characters in total. With `python -S scripts/bar_discovery.py --entry pynbodyext.properties.DehnenBar`, the default response was 195 characters. `--section science` returned 1,129. Counts use LF and stripped CLI output. They are not token counts or a benchmark of agent accuracy.
- Commands: Used the Makefile equivalents on Windows. Distribution synchronization, `uv lock --check`, package Ruff, Ruff on the new tools/tests/example, both project mypy passes, mypy on the audit tools and `python scripts/check_docs.py` passed. Use `python scripts/audit_api.py --check` and `python scripts/audit_registries.py --check` to check reproducibility.
- Environment: uv-managed Python 3.11 on Windows with native extension, SQLAlchemy, SQLite, Agg and two OpenMP threads. The sandbox could not lock the shared uv cache. Verification used a workspace cache. No live PostgreSQL, Linux or macOS validation.
- Review: Check scientific wording and scope before extending to another branch. The selector trusts caller declarations and needs the checkout. It cannot establish actual units, frame or particle membership from names. No hosted issue, push or pull request was requested for the local delivery.
- Suite: The fast run passed 5,751 cases before the final audit additions. The first unfiltered run passed 5,823 and reported one missing ADR link while the paired text was being written. After the link check passed, the unfiltered rerun passed all 5,825 collected cases in 345.26 s, with 11 existing SQLite WAL warnings and one empty-selection warning. The last image-view case was added after collection and passed in the separate 62-case suite. All 20 work-item tests and the staged whitespace check passed.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 at [`36f0446`](https://github.com/wx-ys/pynbody-extras/commit/36f0446e555ac1fa7acdba14e773c1b0fcfb3285).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) later replaced the route interface.
