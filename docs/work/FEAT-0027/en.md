# FEAT-0027 · Read and query versioned SubLink merger trees

[中文](zh-CN.md) · [ADR-026](../../adr/0026-particle-overlap-and-sublink.md) · [Guide](../../database.md)

## Goal

Trace a galaxy to earlier subhalos and their existing results, including after moving the original tree file. Use the source's designation of the main progenitor.

## Acceptance criteria

- [x] Read topology from a SubLink HDF5 file or an in-memory column mapping. Select one subtree with a snapshot and a SubfindID. Keep integer IDs exact and handle skipped snapshots.
- [x] Traverse direct links, the main branch, all ancestors and main-branch merger points. Preserve external pointers in cutouts. Reject contradictory edges, duplicate identities and invalid sibling chains.
- [x] Commit the version, nodes and optional catalogue bindings together. Disallow a second import with the same project, name and revision. Reopen with no particle IO or source file.
- [x] Resolve registered subhalos in either direction, including the saved calculator results of an earlier subhalo. Reject inconsistent bindings.

## Scope and evidence

One HDF5 file or mapping per import. Only topology is copied. No physical mass ratio, cross-snapshot particle matching or automatic multi-file search. Memory scales with the selected nodes. See [verification](handoff.md).

## Outcome

Read-only queries recovered the branch and a pinned result after removal of the source. [TASK-0006](../TASK-0006/en.md) covers the separate check against real TNG data.

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [Platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
