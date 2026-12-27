## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 10:42 +08:00 — Codex @ Windows

- State: review for #161.
- Done: implemented three postprocessors and three detached measurements. A common spectral kernel preserves xyz tensor components for any grid order. The two classifiers can use the same mass-weighted velocity deposit. The anisotropy reuses tidal eigenvalues.
- Verification: 31 focused tests passed. Replayed the signature in a fresh interpreter and executed all snippets in both guides. Independent transforms checked twelve grid and smoothing combinations on three complete multi-resolution snapshots. The single-deposit replay matched the streamed class labels and all 12,662 nearest-cell catalogue samples agreed with direct indexing.
- Next: review the full-volume requirement, the odd derivative convention at Nyquist frequencies, the numerical zero rule and the use of physical gradients with H0. See the pull request for final regression results.
- Commands: `uv run --no-sync python -m pytest -q tests/test_cosmic_web.py`, `uv run --no-sync python examples/cosmic_web.py`, `uv run --no-sync python scripts/refresh_disclosure.py`, `uv run --no-sync python scripts/render_index.py`.
- Failing test: collection initially raised `ImportError` for `TidalAnisotropy`. The rank-one zero-threshold, unsmoothed vacuum and single-precision spatial edge tests then exposed numerical errors. The shared layout now promotes coordinates before conversion.
- Blockers: none. The caller must establish particle completeness from metadata and the selection before supplying the parent box dimensions.
- Files: `pynbodyext/kernels/cosmic_web.py`, `pynbodyext/extensions/postprocessors/cosmic_web.py`, `pynbodyext/products/_layout.py`, public exports and catalogue, `tests/test_cosmic_web.py`, `examples/cosmic_web.py` and paired guides.
- Env: Windows x64, Python 3.11.15, uv 0.13.9.

## 2026-12-27 10:47 +08:00 — Codex @ Windows

- State: review in PR #163.
- Done: verified all six axis permutations against explicit sums over positive and negative Fourier modes. Five small rectangular grids, two smoothing choices and both estimators gave 120 comparisons. All labels agreed and the largest tensor component error was below 3.3 × 10⁻¹⁴.
- Checks: 42 tests passed across the new test module and the package guides. Distribution versions, lock, lint, both typing checks, documentation and catalogue validation passed. PR #163 tracks the complete regression and hosted checks.
- Next: review the numerical conventions and full-volume checks before merging.

## 2026-12-27 11:05 +08:00 — Codex @ Windows

- State: completion record for PR #163 and issue #161.
- Done: a fresh process reopened the stored recipe and reproduced the saved arrays exactly. The unsmoothed trace recovered the input density contrast spectrum within 4 × 10⁻¹⁵ in every shell's variance contribution.
- Checks: the default full run passed 8,184 tests with 11 optional dependency skips. With the table dependency available, 8,124 fast tests and 71 data or slow tests passed without skips. All five PR jobs passed at `59b82e0`.
- Files: paired outcomes, completion metadata, this log and the regenerated work index. Retain the complete item in `docs/work/` through the retention period.
