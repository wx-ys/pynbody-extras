## 2027-01-01 — Stage 1C

- State: in-progress
- Baseline: PR #189 merged at 1ff98bd9 after all five hosted checks passed. Its seven review threads are resolved. One mid-refresh inventory mismatch in the local run passed on the final 485-test catalogue and frame rerun.
- Next: Reproduce W08, W11 and T01–03 with separate SQLite connections. Keep payload inspection available while protecting publication and recovery.

## 2027-01-01 — Verify managed publication

- State: review
- Decision: ADR-094 separates a version from the invocation using it. Shared SQL readers block a pending producer and the ORM checks publication ownership. Use the operation ID for interrupted reuses. Bind an alias when no new measurement is desired.
- Evidence: Separate SQLite connections reproduced premature completion and publication of a pending value. The original copy lost all member uses. The corrected paths passed 123 focused cases, including two writers recovering one manual save and an unchanged study hit. A wider regression exposed a missing pinned-version check on a completed operation. Reinstated one existence check independent of the number of reuses.
- Limits: No external PostgreSQL server was configured. Embedded databases retain separate commits for payload and publication.
- Next: Integrate BUG-0031 and verify both changes on a single PR. No independent human approval is recorded.
