# BUG-0017 · Publish StudyTable files atomically on Windows without hard links

The Windows test environment denied the hard link used by `StudyTable.save()`
with WinError 5. A write failure also triggered WinError 32 when cleanup tried
to delete an open temporary file, hiding the original error.

The [A26 export contract](../../design/database-study-2026-11-16.md#10-acceptance-scenarios)
still applies. Close the staged file in the target directory before publishing
or cleaning it up. Windows rename and POSIX hard links each refuse an existing
target in a single operation. Only `overwrite=True` allows replacement.

[Tests](../../../tests/test_study_table.py) require exactly one of two concurrent
exports to succeed. The loser gets `FileExistsError`, the winner's complete
table loads, and no temporary file remains. An interrupted write preserves the
old file and reports the original error.

[Verification](handoff.md)

## Outcome

All five Windows A26 tests passed after three initial failures. Concurrent writers produced one readable table. Failed writes preserved the original.

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [Platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
