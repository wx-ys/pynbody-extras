## 2026-12-28 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-28 — Local verification

- State: review
- Done: defined the retention and architecture decision, promoted durable checks, retired 48 completed records, checked 67 recent outcomes, kept two prior open items, localized discovery and unified database, history and kernel contracts. Three cold readers traced four representative changes. See the bilingual evidence in docs/design/locality.md.
- Next: check the final reruns and request human review of ADR-079, the import boundary and handling of invalid scientific inputs. Keep the work item open through integration.
- Commands: run scripts/archive_work_item.py --expired, scripts/check_docs.py --check-retention --base origin/main, tests/import_graph.py --private-base origin/main, scripts/refresh_disclosure.py --check and benchmarks/compare/local_context.py --baseline PATH with the managed interpreter. Run the check and test-all targets or their equivalents. Build and probe both distributions.
- Failing tests: concurrent worktrees claimed the same ID. Deleting the promotion field bypassed review. Detached timeline coverage, private import guards, immutable element defaults and facade duplicates initially failed. Cold lookup missed indirect consumers. Regression checks now cover these cases. A concurrent fast run also caught a transient difference between an edited guide and the generated catalogue. Refresh before testing a frozen checkout.
- Passing checks: first full run 9,061 passed with 11 optional skips. All 101 tests in the six affected table and database files passed with the optional dependency in an isolated overlay. Native gravity, numerical controls, typing, catalogue, guides, examples, binary and source packages and installed probes passed. See the decision for remeasurement guidance.
- Blockers: none for review. Optional external thermochemistry tables were unavailable for comparison. No persisted format change.
- Files: see ADR-079, the work process, the owner map and the paths in meta.json.
- Env: Windows, managed interpreter 3.11.15, native build, local simulation fixtures, two computation threads.
