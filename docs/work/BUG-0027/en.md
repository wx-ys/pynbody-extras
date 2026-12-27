# BUG-0027 · Retry temporary Windows locks when publishing the work index

[简体中文](zh-CN.md) · [Integration](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0034/en.md)

## Reproduction

While verifying [PR #174](https://github.com/wx-ys/pynbody-extras/pull/174),
the archive test that publishes a second task during rendering left the new
task out of the index. Repeating the original fixture and test in fresh
temporary directories reproduced the error once in 30 attempts on Windows.

```text
scripts/render_index.py, write_index
    pending.replace(INDEX)
PermissionError: [WinError 5] Access is denied
```

## Acceptance criteria

- [x] Retry an atomic replacement after transient access denial or a
  sharing violation on Windows. Refresh the work items before retrying
  so a concurrent addition is included on the next successful write.
- [x] Stop after bounded delays and propagate persistent failures.
  Other permission errors must surface immediately. Keep the existing
  index intact when replacement never succeeds.
- [x] Keep the existing checks for changes during publication, invalid
  work items, and the bilingual history.

## Verification

Exercise transient and permanent errors deterministically. Run
`uv run --no-sync python -m pytest tests/test_docs_work_items.py`,
repeat the interleaved archive test in fresh directories and run
the complete integration suite.

## Outcome

Only a failed atomic replacement with error code 5 or 32 enters the
retry path. Wait 10, 20, 40 and 80 ms before successive retries.
Read the current work items again after each delay. The final error
propagates if all five attempts fail.

Four of six new cases failed before the change. All 32 work-item
tests passed after it. The original archive interleaving passed in
50 fresh directories. With a real file reader blocking replacement
for 25 or 55 ms, the next publication included the new task. When
the reader stayed open, the error reached the caller and the previous
file was unchanged. This experiment reproduces the access error.
It cannot identify the process responsible for the original occurrence.
