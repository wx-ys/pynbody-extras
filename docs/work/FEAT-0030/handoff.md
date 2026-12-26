## 2026-12-16 · Initial scope

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Use the existing property and array utility layers for shell rates and ordered ID lookup.

## 2026-12-16 · Implementation and local verification

The first checks ran in a development checkout based on `244b2af` with other work in progress. The integration checks below use a clean baseline.

### Red → green

- Missing `RadialMassFlux` initially caused an import error. Two additional regressions exposed unsigned speed negation (measured +2 instead of −6 Msol/Gyr) and negative input masses. Resolve the scalar parameters to floats and reject negative masses. All 20 cases passed, including the indexed Gadget view and a recipe cache hit.
- The first 15 ID cases failed with missing `match_ids`. Another case exposed NumPy treating a duration as an integer. All 17 ID cases passed. A separate seeded comparison agreed with exact Python integer lookups for 8,100 cases.
- The Gadget 3 check matched 161,917 out of 172,955 Subfind gas IDs against 2,076,907 snapshot gas IDs. Both row arrays agreed with `np.intersect1d(..., return_indices=True)` after restoring query order. All 11,038 misses were present in the snapshot star view. No physical history was inferred.

### Commands

Windows, CPython 3.11.15 and pynbody 2.8.0. Make was unavailable, so the Makefile steps ran directly. The full run added pandas only to a temporary uv environment. No project dependency was changed.

```powershell
$env:PYTHONUTF8 = "1"
.venv/Scripts/python.exe -m pytest -q tests/test_radial_mass_flux.py tests/test_match_ids.py
.venv/Scripts/python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.venv/Scripts/python.exe -m ruff check --no-fix pynbodyext
.venv/Scripts/python.exe -m mypy pynbodyext
.venv/Scripts/python.exe scripts/check_docs.py
.venv/Scripts/python.exe -m pytest -q -m "not data and not slow" --tb=short -rs
$env:OMP_NUM_THREADS = "2"
$env:MPLBACKEND = "Agg"
uv run --no-sync --with pandas==3.1.2 --default-index https://pypi.org/simple python -m pytest -q -rs --tb=short
```

Version sync, lock, Ruff, mypy (152 modules) and docs passed. The fast run passed 2,226 tests, skipped seven optional pandas cases and deselected 11. The full run passed all 2,244 tests in 291.04 s with one existing warning about an empty ParamSum selection. Both guides' examples ran in the project environment.

首次验证在含其他开发改动的工作区中完成。流率和 ID 接口起初缺失，补测还复现了无符号阈值取负溢出、负质量反转流率、时间间隔误判为整数三种情况。修复后新增的 37 项测试全部通过。已核对 Gadget 数据，确认匹配结果取决于参考粒子族。全量测试在临时叠加 pandas 的环境中通过 2,244 项，仅原有空选集用例发出警告。

## 2026-12-16 · Documentation

The [English](../../../README.md#shell-flux-and-particle-ids) and [Chinese](../../../README.zh-CN.md#球壳流率与粒子-id) examples now live directly in the README files. The work item and verification steps are self-contained.

中英文 README 均已直接给出用法。工作项和验证步骤可独立阅读，无需本机开发笔记。

## 2026-12-16 · Integration on `3cf30f3`

Applied only FEAT-0030 to the main branch after PR #63 in a separate checkout. Version sync, the lock check, Ruff, mypy (152 modules) and the documentation checks passed. The two feature suites, package layer contracts and work item tests passed all 61 cases.

在合入 #63 的主分支基础上单独验证 FEAT-0030。版本同步、锁文件、Ruff、mypy（152 个模块）与文档检查均通过。两组功能测试、包分层和工作项测试共 61 项通过。

The full Windows suite on this baseline passed all 2,310 tests in 237.39 s, including the Gadget and Arepo fixtures, pandas projections and packaging tests. The existing empty-selection warning appeared once.

该基线下的 Windows 全量测试共 2,310 项，全部通过，耗时 237.39 秒。覆盖 Gadget 和 Arepo 数据、pandas 投影和打包检查。原有空选集警告出现一次。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #65](https://github.com/wx-ys/pynbody-extras/pull/65) merged on 2026-12-16 at [`956f9ce`](https://github.com/wx-ys/pynbody-extras/commit/956f9ce4d44a43e2391cd6bd3bf7ad4cec1467fd).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
