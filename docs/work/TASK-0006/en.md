# TASK-0006 · Validate a SubLink main branch and Study timeline on a TNG cutout

[中文](zh-CN.md) · [FEAT-0027](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0027/en.md) · [FEAT-0028](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0028/en.md) · [Handoff](handoff.md)

## Context

Synthetic tests establish traversal and persistence. Choose one TNG50 cutout with a known descendant, independently checked progenitors and matching catalogue revisions. Keep particle data outside Git.

## Acceptance and verification

- [ ] Record release, tree revision, snapshot and SubfindID. Independently follow the source FirstProgenitorID pointers and compare every (SnapNum, SubfindID) with the imported branch.
- [ ] Withhold one catalogue binding. Verify that Study keeps the real node and the correct missing reason, without adding skipped snapshots. Compare one measurement and its units to a direct calculation.
- [ ] Reopen without the source tree and verify the pinned receipt and exported timeline. Record discrepancies and data provenance before drawing scientific conclusions.
