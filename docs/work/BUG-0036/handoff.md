## 2027-01-02 — Codex, Stage 4 third batch

- State in-progress. Work from main at 86d62f0d, after the geometry review. See [ADR-100](../../adr/0100-formation-and-wind-budgets.md) and the [work item](en.md).
- Reproduction uses synthetic particles. The first 43 checks gave 32 failures and 11 passes. With the complete set of 50, loading the identical baseline tree gave 39 failures and 11 passes. Some cases exercise new options and clearer validation messages, not separate scientific defects.
- At a 100 Myr left endpoint, changing the sample from 1000 to 1001 entries changed 1 Msol/yr to zero. An early positive scale factor could give a nonfinite time. Equal wind velocities gave different percentiles under row permutations. With opposite contributions of magnitude 1e16 and seven unit contributions across width 2, the correct residual is 3.5 in the input rate unit. For a transport subclass using Msol/Gyr, a loading of one came back as 1e9. Shared upstream edits could change the reported flux after division.
- Preserve existing physical parameter checks. The wrapped rate, speed and window controls already passed in the common parameter path. Concentrate changes in the epoch conversion, projection, transport reducers and loading postprocessor. Check separate metal and side arrays, selections and detached recipe replay.
- Reproduction command `uv run --no-sync python -m pytest tests/test_stellar_window_inputs.py tests/test_transport_budgets.py`. The baseline lacks the two new files. Use the new tests with the baseline package for comparison.
- No change to calculator execution, import boundaries or native architecture. No changes to pinned results.

## 2027-01-02 — Codex, integration

- State review. All 50 new controls pass. All 700 focused checks pass. An independent manufactured sample used integer multiplicities, eight row selections including repeats, three shells, two angular zones and five levels. Explicitly replicated samples agreed on 480 quantile entries and integer sums agreed on 72 signed rates.
- Use the locked workspace with Python 3.11.15, NumPy 2.3.5, pynbody 2.8.0 and the rebuilt native extension. Ran the Makefile commands via uv, including dependency and version checks, Ruff, both mypy commands, private imports, docs and generated API disclosure. The 410-tool documentation audit reported zero issues.
- All 604 test modules including slow and local data tests ran in four disjoint pytest groups. a-d 2325 passed, e-o 3032 passed, p-r 2164 passed, s-z 3451 passed. Total 10972 passed and 11 optional skips. All six affected modules passed separately with pandas (101 tests). External PostgreSQL was disabled.
- Preserve the selected percentile method, time convention and sample in any comparison. Historical pins remain available. Recompute with the original inputs before comparing the affected recipes. Stellar epoch conversion can be costly for a large set of distinct scale factors. Numerical sign diagnostics cannot bound physical velocity or centering errors. Metal input semantics and wind versus stellar selection remain caller responsibilities.
- Next step is review of the [version and recomputation table](../../adr/0100-formation-and-wind-budgets.md) and hosted checks. No local blockers.

## 2027-01-02 — Codex, PR #195 follow-up

- Reproduced the lost expansion sign on either side of a cancellation and false parent-mass failures in both geometries. The original bound counted velocity rounding in both terms. Expansion now includes only position input uncertainty. Keep velocity and position precision for the dot product. Compare the original mass representations with each column's rounding allowance and no absolute floor.
- Moved the two array routines to kernels.radial and kernels.moments under the existing package boundaries. Test both direct calls and live measurements, including unoccupied groups and invalid or masked samples.
- Before edits 11 checks failed including the missing kernel imports. All 64 new controls and all 767 focused checks now pass. Full suite 10986 passed, 11 optional pandas skips. All six pandas modules passed separately (101 tests). Both typing passes, Ruff, import and documentation checks and the 410-tool audit passed. External PostgreSQL was not run. No further version bump within this unreleased change.

## 2027-01-02 — Codex / integration

Verified [#195](https://github.com/wx-ys/pynbody-extras/pull/195) (`de577b98`) in the history of `1c9f09d0`. The integrated rerun passed [the stellar window inputs tests](../../../tests/test_stellar_window_inputs.py) and [the transport budgets tests](../../../tests/test_transport_budgets.py). Closed at the documented scope.
