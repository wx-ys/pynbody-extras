## 2026-12-26 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-26 · Entry audit and archive

- State: in-progress
- Failing test: the new coverage checks failed in both languages for missing science guides and for links to retired source paths.
- Done: matched the 16 completed records through 2026-11-26 to the clean files in b06fdef, then ran the archive writer in completion order. SPIKE-0002 has no independent PR field. Its design and FEAT-0018 entered main together in PR #56.
- Commands: scripts/render_index.py, scripts/archive_work_item.py --id <ID>, scripts/check_docs.py
- Next: reconcile December work, verify links, examples and the installed catalogue.

## 2026-12-26 · Documentation and queue verification

- State: blocked on publication. Local documentation and checks complete.
- Done: Compared each closure with first-parent Git history and its acceptance evidence. Recorded the merge date and PR without changing the dates in earlier handoffs. BUG-0024 also has the completed geometry checks and compatibility run linked from the PR.
- Done: Kept the original proposals and decisions separate from merge evidence. Pinned links to removed files at revisions that contain them. Added pointers for the retired route catalogue, migration aliases and database readers.
- Failing test: The science index omitted AREPO, observation panels and X-ray maps. The link check caught the retired SPH paths and obsolete references in work specifications. The volume walkthrough reused a Cartesian scene variable for Voronoi data, breaking a later projection.
- Verification: Checked paired monthly rows against Git, 120 distinct revision-qualified paths, 118 Markdown fragment references and the append-only log prefixes. Both entry guides and both particle walkthroughs ran in order. The science and agent guides had 152 matching Python block pairs. Tested 125 topical examples in English with local or synthetic inputs, including a loopback worker. No live remote SSH, production APEC calibration or independent TNG tree comparison.
- Commands: `examples/first_analysis.py` and `examples/save_results.py` passed. Refreshed the release catalogue and read the new sections through `disclose()`. The focused guide, onboarding, catalogue and archive tests passed (47).
- Env: Windows, uv project environment, Python 3.11, Matplotlib Agg. The two complementary pytest selections cover the suite.
- Verification: Distribution versions, lockfile, Ruff, both mypy checks, docs and packaged catalogue checks passed. Fast suite 7,454 passed. Data and slow suite 71 passed. The 13 warnings cover SQLite WAL, an empty selection and an upstream deprecation.
- Blockers: No external issue or PR was published. The branch is available locally for review.
- Next: Link the PR and record completion after integration. Respect the retention period for December items.

## 2026-12-26 · Integration in PR #147

- State: done on integration into main
- Done: Published the archive and guide updates in [PR #147](https://github.com/wx-ys/pynbody-extras/pull/147). The closing change updates only this record and the generated work index.
- Verification: The Windows checks above cover the guide changes. A separate Git tree check confirmed the case of 2,833 local link targets and matched the 16 archive entries and 61 closures to their source commits.
- Commands: `scripts/render_index.py`, `scripts/check_docs.py`, `python -m pytest tests/test_package_guides.py tests/test_docs_work_items.py`, `git diff --check`.
- Next: Keep the completed item in the work directory for the retention period.
- Blockers: none
