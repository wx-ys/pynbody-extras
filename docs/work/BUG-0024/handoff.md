## 2026-12-24 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-24 16:13 +08:00 — Codex @ Windows

- State: review
- Done: Limited the gravity tolerance to the paired float-source versus dense
  double comparison. The solver still promotes sources and preserves target order.
  Reused each signed distance for the two adjacent edges of a Voronoi face,
  including its closing edge. Larger faces reuse a vector within the cut.
  The 1e-9 pre-normalization partition check is unchanged.
- Failing test: [Run #32](https://github.com/wx-ys/pynbody-extras/actions/runs/51525766466)
  on 36f0446 reported eight gravity failures on each of Ubuntu and macOS, plus
  nine Ubuntu Sibson failures. The usual local build passed. In an isolated
  GCC build, evaluating x*y products with different FMA orders in the distance
  loop and at the closing vertex reproduced the overlap exception on two
  periodic sites and one query from seed 9. This models different code
  generation without assuming a particular instruction sequence on the runner.
- Commands: Rebuilt with `uv sync --frozen --all-packages --all-extras --reinstall-package pynbodyext-core`.
  The MSVC focused suite passed 187 tests. The final native Sibson file passed
  four tests including the added 24-sided prism. GCC 14.1 passed 81 geometry
  and integration tests both with contraction enabled and in the isolated
  rounding experiment before adding the prism check. Standalone g++ gravity
  tests passed with OpenMP.
- Next: Verify the full Windows suite and manual cross-platform run on the PR.
  Record the final workflow and check results on the PR for review.
- Blockers: none
- Files: `cpp/measurements/voronoi.cpp`, `tests/test_gravity_views.py`,
  `tests/test_viz_sibson_native.py`
- Env: uv workspace, Python 3.11, MSVC and MinGW GCC 14.1

## 2026-12-26 · Integration check

- State: done
- Done: [PR #134](https://github.com/wx-ys/pynbody-extras/pull/134) merged on 2026-12-24 at [`d43a4b8`](https://github.com/wx-ys/pynbody-extras/commit/d43a4b814db455d5c3ef3207f84411baced361a1).
- Verification: Checked the merge against the paired acceptance record and the evidence above. See the [compatibility run](https://github.com/wx-ys/pynbody-extras/actions/runs/51543464376).
