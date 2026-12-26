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
