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

- [PR #123](https://github.com/wx-ys/pynbody-extras/pull/123) covers [issue #122](https://github.com/wx-ys/pynbody-extras/issues/122).
  Review the APIs, examples and bilingual guides. The specification is in `de765bf`,
  implementation and examples in `c85638f`, guides in `f603ca0` and final guards in `02d27e1`.
- Both entry points use the same full-field scale fitting, registered detector
  edges and Panel annotations. Templates run top to bottom and pixel labels
  follow image order. Detached images need an explicitly common frame.
  Colour bars use the actual mappable and a dedicated axes or inset.
  SPH optimization and mixed RGB page layout remain separate work.
- Initial red run had 18 failures for missing interfaces and examples.
  An invalid colour-bar option left a callback that broke later changes
  to the original artist. Further red cases showed invalid scale limits
  drawing only the first layer, two views writing the same bar axes and
  an inset changing an unrelated shared viewport. These cases now pass.
- Windows with uv and Agg. The fast suite passed 5,531 tests with 70 deselected.
  The full suite passed 5,601. Both emitted 12 existing warnings about SQLite
  WAL and an empty snapshot. Those runs started before four additional cases
  for colour limits and axes reuse. The final focused run passed 125 tests
  including all 24 in `tests/test_panel_partition.py`. Distribution checks,
  lockfile, Ruff, both mypy runs and documentation checks passed. No live
  PostgreSQL or cross-platform runs were performed locally.
- Rerun `uv run --no-sync python -m pytest -q tests/test_panel_partition.py`.
  The commands in [examples](../../../examples/README.md) cover synthetic
  plots, an optional fresh snapshot and NPZ replay. The four 1000² SPH maps
  from the local box matched the direct SPH prototype exactly. Each mask
  agreed pixel for pixel with the reference. The initial and replayed PNGs
  were byte-identical. All layouts assigned each pixel once. The magnetic
  conversion is specific to the source run. Raw snapshots and generated
  artefacts were kept out of version control.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #123](https://github.com/wx-ys/pynbody-extras/pull/123) merged on 2026-12-23 at [`8ef553e`](https://github.com/wx-ys/pynbody-extras/commit/8ef553e8de1b10dd2056d9cc38faa530764e7216).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
