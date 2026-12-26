# TASK-0028 · Refresh the entry guides and reconcile the work archive

## Context

The root guide puts database use before installation. The science index misses worked examples and some decisions link to retired files. Merged changes still appear in the open queue.

## Goal

Give readers a short, runnable path from installation to measurement and make historical evidence easy to find.

## Acceptance criteria

- [ ] Both languages cover installation, a first calculation, links to the current catalogue and all topical guides.
- [ ] Check examples and local links. Distinguish implemented decisions from proposals and superseded workflows.
- [ ] Reconcile the queue against merge and acceptance evidence. Keep unfinished validation visible.
- [ ] Archive only eligible completed items with paired monthly rows pointing to a commit containing each full item. Preserve append-only logs and refresh the index and packaged guides.

## Test plan

Check navigation, run the examples, verify the archived files in Git and run the Makefile checks on Windows.

## Non-goals

No changes to scientific methods, public APIs or the retention policy.
