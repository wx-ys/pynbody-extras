## 2026-12-24 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-24 — local implementation and evaluation

- State is review. The work remains local by explicit request. No issue, push or PR.
- `62287b9` added the English schema 2 reader, paired contributor guides and 715 source docstrings. AST comparison against `586864e` found only documentation changes in the 158 modified scientific modules outside the reader. All 821 missing member summaries are covered.
- `eb35695` reduced repeated response data, exposed member annotations, separated generic extension criteria from the gravity example, linked registration guidance and added a fixed-window example. The final release also has an explicit return contract for `ProfileInfo.rss_used`.
- Red evidence included the unsupported level and compact options, absent member and registry summaries, lowercase heading lookup, missing annotation records, two-sentence introductions and the last missing L2 property contract. The original five overview and language failures were migrated to the documented schema 2 behavior. A collection attempt overlapped sdist staging and passed on rerun after the temporary directory was removed by the builder.
- Windows CPython 3.11.15 in the uv environment passed the Makefile-equivalent version, lock, documentation, registry, inventory, catalogue, Ruff and mypy checks. Fast pytest passed 6,586 with 70 deselected. Full pytest passed 6,656. Each reported 13 warnings from SQLite WAL checks, the empty selection fixture and a deprecated upstream function. The focused release check passed 266 cases including complete member L2 coverage.
- The offline core sdist, Windows core wheel and metapackage wheel passed the installation artifact pair check. With site packages disabled, the release reader traversed 4,593 nodes and 10,989 named sections including linked and paged text. No scientific modules were imported.
- See [results](en.md), [criteria](cases.json) and [traces](calls.json). Replays verified all 225 requests from three rounds, including two invalid requests in the middle round. The installed release reproduced the final 69 responses exactly. All six extension implementations passed [synthetic probes](probes.py).
- Review the schema transition, partial member science and example coverage, and additional cost on Q3 and Q10. The same English tasks were reused for tuning and comparison. Cross-platform execution and generalization to unseen questions remain untested.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 at [`36f0446`](https://github.com/wx-ys/pynbody-extras/commit/36f0446e555ac1fa7acdba14e773c1b0fcfb3285).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) later replaced the route interface.
