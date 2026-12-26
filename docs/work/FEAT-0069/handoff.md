## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Windows review

- [PR #121](https://github.com/wx-ys/pynbody-extras/pull/121) covers [issue #120](https://github.com/wx-ys/pynbody-extras/issues/120). The next step is review.
- Specification `b1f4b1a`, implementation and tests `f679f94`, guides `971b085`.
  Both `viz.panels` and `plot.panels.draw` accept `mosaic`, `gridspec_kw` and `cbar_axes`.
  Regular grids and caller-owned axes remain available. Dedicated colour bars
  stay outside the image panel mapping. Use explicit slots for nonadjacent
  groups when setting manual margins to avoid overlapping placement.
- Before implementation, 19 cases failed on the new keywords. A later test
  reproduced the wrong orientation for a vertical `make_axes_locatable` slot.
  Resolve the axis locator before testing the width and height.
- Windows, uv-managed environment, Agg. The fast run passed 5,510 tests
  with 70 deselected. The full run passed 5,580 tests. Each emitted 12
  warnings about SQLite WAL and empty snapshots. Both suites started before
  the divider regression was added. The final focused run passed 121 tests
  including that case. Distribution metadata, lockfile, Ruff, both mypy
  invocations and documentation checks passed. No live PostgreSQL or
  cross-platform runs were performed locally.
- To reproduce the new tests, run `uv run --no-sync python -m pytest -q tests/test_panel_mosaic.py`.
  Run `uv run --no-sync python examples/panel_mosaic.py` from the repository root.
  The output `.cache/panel-mosaic/left-large.png` matched the native GridSpec
  reference byte for byte. Checked panel and bar alignment, camera registration
  and reuse of measured pixels without tracing rays. All 20 Python blocks
  across the paired panel and plot guides executed under Agg.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #121](https://github.com/wx-ys/pynbody-extras/pull/121) merged on 2026-12-23 at [`13c7c8a`](https://github.com/wx-ys/pynbody-extras/commit/13c7c8a13eb37cc5bab234676a879907e97851e7).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
