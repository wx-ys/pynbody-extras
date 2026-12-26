# History

[English](README.md) | [简体中文](README.zh-CN.md)

[Open work](../work/INDEX.md) · [November 2026](2026-11.md) · [October 2026](2026-10.md)

If an ID is missing from the open queue, look in [retained work](../work/) first.
Recently completed items stay there until the next release or for 30 days.
For older items, open the month of completion and follow **Details** to find both
specifications and the handoff in Git.

## Layout

```text
docs/history/
  2026-10.md          # English ledger for one month
  2026-10.zh-CN.md    # Chinese ledger for the same month
```

One file per month, always as an English/Chinese pair. One row per archived
item. Do not create a yearly file.

## What a row means

```markdown
| 2026-10-21 | BUG-0001 | bug | Execution tree renders the full graph | [2088326](...) | [work item](...) | [#21](...) |
```

- `Commit` points at the last commit that still contains
  `docs/work/<ID>/`.
- `Details` points at the work-item directory in that same commit.
- `PR` links to the recorded pull request or, when only an issue is recorded, to that issue. A dash means neither was recorded.

The deletion commit must not be used as the `Commit` link: the work item no
longer exists there.

## Archiving

Check the [retention period](../README.md#completing-and-archiving) before running the command.
The script checks the committed `done` record and its `completed` date. It does not calculate the
30-day interval or look up releases. Check for incoming links before removing the local directory.
For a historical citation, link to the file at the commit in the ledger.

```bash
make archive-item ID=BUG-0001
```

The command appends one row to both language files for the completion month,
deletes `docs/work/<ID>/`, and regenerates `docs/work/INDEX.md`. Review and
commit the result as a separate commit.

## Rules

- IDs are never reused. `new_work_item.py` scans both active and archived IDs.
- Reopening an item means a new ID with `related: ["OLD-ID"]`.
- Do not hand-edit rows except to correct a broken link; the archive script is
  the normal writer.
- Keep the English and Chinese tables in the same order with the same IDs and
  commit SHAs.
