## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — FEAT-0071 in review

- [PR #125](https://github.com/wx-ys/pynbody-extras/pull/125) addresses
  [issue #124](https://github.com/wx-ys/pynbody-extras/issues/124) on top
  of the merged partition work. Review the RGB geometry and import order,
  display-space connections and [six-panel example](../../../examples/zoom_panels.py).
- Before implementation 21 RGB and example cases and four initial connection
  cases failed. Additional regressions exposed a zero-width extent, offset
  rectangles and narrow projected ellipses. The first repository runs found
  two failures in `test_plot_image_ownership.py`. Explicitly re-exporting the
  same numerical class from `plot.image` preserves both import orders and
  the existing wildcard surface. All existing tests remain unchanged.
- Windows with the uv-managed environment and Agg passed 5,565 fast tests and
  5,635 full-suite tests. Both runs reported the same 12 SQLite WAL and
  empty-snapshot warnings.
  The 336 focused cases include all 30 new tests. Version metadata, lockfile,
  Ruff, both mypy passes and the bilingual documentation checks passed.
  No live PostgreSQL or cross-platform tests were run locally.
- Recheck with `uv run --no-sync python -m pytest -q tests/test_panel_rgb.py tests/test_panel_connections.py tests/test_plot_image_ownership.py`.
  On a local TNG-style zoom snapshot, all four scalar maps and two stellar RGB
  arrays at 1000 pixels per side matched the standalone prototype exactly,
  along with the halo centre, masses and face-on matrix. PNG replay from NPZ
  was byte-identical for both the synthetic and real examples. Checked PDF
  export, inverted axes, resizes and RGBA transparency on a black background.
  Snapshot files, cached arrays and plots stay local.
- The [recipe](../../../examples/README.md) documents the selection and spin
  assumptions. This verification covers one snapshot. Keep camera registration
  explicit for unrelated views. Time series and SPH optimisation remain separate.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #125](https://github.com/wx-ys/pynbody-extras/pull/125) merged on 2026-12-23 at [`7b327a9`](https://github.com/wx-ys/pynbody-extras/commit/7b327a9ba8b4d927580e23e54e0a35972dbdca29).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
