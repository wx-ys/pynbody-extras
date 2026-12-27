## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 · PR #170 integration

- The existing large-offset comparison failed on two input precisions in
  [the compatibility job](https://github.com/wx-ys/pynbody-extras/actions/runs/52101841215/job/161104436603).
  Forcing contraction in the numerator reproduced both errors locally.
  Four cold-pixel cases and the pooled-map control also failed without it.
- Reuse rounded products, subtract an observed reference when differences
  are exact and guard cancellation for opposite streams. Keep the dispersion
  centred in every case. No change to the aperture solver or tolerances.
- The isolated threaded build passed 69 tests including the projected
  maps, numerical kernels and layer checks. The recorded comparison uses
  seed 1177 and four sets of 40,129 samples each. Rerun
  `uv run --no-sync python -m pytest tests/test_projected_kinematics_native.py tests/test_projected_kinematics.py tests/test_numerical_kernels.py`.
  The PR records the final build, suite and platform checks.
