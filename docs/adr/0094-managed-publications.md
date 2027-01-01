# ADR-094 · Recover one managed publication

[简体中文](0094-managed-publications.zh-CN.md) · BUG-0030 · 2027-01-01

An immutable receipt identifies a measurement. The operation ID identifies the invocation that produced or reused it. Only Database can finalize its managed Run. The standalone repository can still own other runs and link confirmed results. A read-only projection of the optional save journal keeps SQL and ORM independent of Database imports. The default table prefix participates. Standalone tables and custom prefixes stay independent.

## Interruption

Record intent and receipt before the payload commit. Confirm the Run, link, summary, observations and alias together under the metadata writer. Keep the two commits separate. An interrupted producer blocks current lookup until confirmation. Its pinned result remains inspectable with `publication_pending`. Recover and fetch again before publication. An interrupted reuse leaves the confirmed result available.

Recover with the original operation ID and pin. A pin alone selects the producer. Confirmed summaries carry a producer pointer. For earlier or pending writes select a unique producer by exact receipt. Repeated recovery checks the link and immutable version without rewriting history. The caller retains the exception when an acknowledgment is lost. No automatic retry or metadata repair is implied.

## Evidence

A name follows the current recipe. Binding a name appends no version. Re-saving always creates a version. Only an unchanged same-database encoded measurement with matching provenance can copy recorded outputs and uses. Keep the original source pin separate from the latest destination. Modified and foreign copies declare missing evidence. Retain the caller's obligation to avoid mutating scientific buffers during a save.

See [interrupted invocations](../../tests/test_publication_recovery.py), [ownership](../../tests/test_managed_run_ownership.py), [shared readers](../../tests/test_shared_publication.py) and [evidence](../../tests/test_republished_observations.py).
