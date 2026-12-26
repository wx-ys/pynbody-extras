## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 16:24 +08:00 — Codex @ Windows

- State: review
- Done: Added the source catalogue, local ColorScheme, two formula-generated Cubehelix maps and reversals. The image extra provides cmyt on demand. Both examples accept --colors. Preserved existing drawing defaults and replayed the saved velocity style. Documented all 13 curated names and the annotation colours in both languages.
- Next: Review issue #116 and the sample colours. Cross-platform CI is manual. A recording stores a name, so it still needs the provider or a custom registration at playback.
- Commands: Windows equivalents of make check and make test-all with uv run --no-sync python. Distribution metadata, uv lock --check, Ruff, both mypy checks and docs passed. Fast pytest passed 5,439 cases with 70 deselected. Full pytest passed 5,509 cases in 355.54 s with 12 existing SQLite WAL and empty-snapshot warnings. Ran the Python blocks in both guides. Compared every RGBA sample in both directions with ArepoVTK 10b14c1 and with plotbin registered first. Rendered a synthetic spiral and 644 gas sites in the 22 kpc cosmobox_015 region at 161 × 161. A 101 × 101 explorer replay produced a byte-identical PNG on this machine.
- Failing test: tests/test_astronomy_colors.py initially lacked the new maps, catalogue, settings and optional dependency. After installing cmyt, first use on an image bypassed registration. Follow-up tests exposed first-use failures in overlays and mutable reverse palettes. All pass now.
- Blockers: None. Linux and macOS were not run.
- Files: pynbodyext/plot/image/cmaps.py, drawing adapters, examples/colors.json, examples/viz_colors.py, docs/plot_colors.md and docs/plot_colors.zh-CN.md.
- Env: Windows, Python 3.11.15, uv 0.13.9, NumPy 2.3.5, Matplotlib 3.10.7, pynbody 2.8.0, cmyt 2.0.4 and plotbin 3.2.0.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #117](https://github.com/wx-ys/pynbody-extras/pull/117) merged on 2026-12-23 at [`cc5fc78`](https://github.com/wx-ys/pynbody-extras/commit/cc5fc7874a941b053efe16ad99f94338b9b02e06).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
