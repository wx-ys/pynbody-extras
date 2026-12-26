## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Draft prepared for human review

- [Issue #127](https://github.com/wx-ys/pynbody-extras/issues/127) requests a
  separate design for P4 and P5. See [ADR-058](../../adr/0058-centre-sampled-sph.md)
  and its [translation](../../adr/0058-centre-sampled-sph.zh-CN.md).
  The proposal covers 2-D centre sampling only. No runtime files changed.
- Reviewed the current slab planner, native range clipping, ownership
  rules and normalized moment arithmetic at `7b327a9`. Prior local measurements
  were made on Windows with pynbody 2.8.0, four OpenMP threads and a 1000 × 1000
  detector. The six full-population rows checked the interval filter against
  the existing builder. The smaller end-to-end control retained the original
  particle order and smoothing lengths in a seeded sample of one in 64.
  The event index and fused reductions remain proposals. No new simulation
  run or native rebuild was performed for this documentation change.
- After allocating the work item, `python scripts/check_docs.py` reported a
  stale index. Ran `python scripts/render_index.py`, then the checker passed.
  The uv-managed interpreter passed 28 tests in `tests/test_docs_work_items.py`
  and `tests/test_package_guides.py`. Checked local links, matching inline
  code and acceptance criteria, and reviewed the translation.
- Next, review the indexing strategy, memory limits and the first set of
  additive statistics. Track implementation and its numerical acceptance
  separately after approval.

## 2026-12-23 — [PR #128](https://github.com/wx-ys/pynbody-extras/pull/128)

- Submitted the independent bilingual proposal for maintainer review.
- P4 and P5 remain unimplemented. Review the three questions in the proposal before changing native code.

## 2026-12-23 — Maintainer approval

- Approved staged implementation of the event index and additive reductions. [Issue #130](https://github.com/wx-ys/pynbody-extras/issues/130) tracks thresholds and numerical verification. Normalized statistics retain ordered pairs.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #128](https://github.com/wx-ys/pynbody-extras/pull/128) merged on 2026-12-23 at [`4e12d91`](https://github.com/wx-ys/pynbody-extras/commit/4e12d91daa0a9ac8ccf8930a2b2bdd999b7fb2e0).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
