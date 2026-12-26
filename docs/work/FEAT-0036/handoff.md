## 2026-12-20 — Verification / 验证记录

The initial focused tests failed to collect because the new modules or
public measurements were missing. Additional cases exposed a formation
window losing a boundary during time conversion, an event receipt from
an unrelated branch input, and changed length and velocity units on
detached kinematic maps. All have regression coverage. The disk frame
restoration case uses a Pipeline, which owns cleanup between outputs.

The seven new test files pass all 120 cases. In particular, the combined
feedback pipeline checks the scalar rate against both time and spatial
bins. Its replayed and serialized results also reproduce the gas luminosity
and retain aperture and coverage measurements.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MPLBACKEND = "Agg"
uv lock --check
& $python scripts/sync_distribution_versions.py --check
& $python -m ruff check --no-fix pynbodyext
& $python -m mypy pynbodyext
& $python scripts/check_docs.py
& $python -m pytest -q -rs --tb=short -m "not data and not slow" -p no:cacheprovider
& $python -m pytest -q -rs --tb=short --durations=10
```

Version, lock, Ruff, formatting, mypy (174 source files) and documentation
checks passed. The fast suite passed 2,874 tests with 21 deselected. The
full local suite passed 2,895 tests in 257.69 seconds without skips.
Nine existing SQLite WAL version warnings and one empty-selection warning
remained. Distribution builds used the local dependency cache.

The [guide](../../formation_and_feedback.md) examples ran locally, including
the final example on a synthetic branch with missing observations. An
independent run on the first Gadget3 test halo covered 3,403 stars and
4,410 gas particles. The birth-mass estimate over 100 Myr was 76.96 Msol/yr
and the instantaneous gas estimate was 80.32 Msol/yr. The rate agreed
across the history, spatial bins and wind denominator. The integrated
luminosities agreed across both gas diagnostics using controlled electron
and hydrogen densities and a constant band coefficient. This checks the
integrations only. The oxygen column test checks elemental mass conservation.
No additional model data was downloaded.

新增模块与公共测量缺失时，首批用例在收集阶段失败。新增回归还捕获了形成时间窗口的浮点边界、
其他分支输入的结果回执和离线运动学图换算单位后重组的问题。盘面参考系恢复测试使用
Pipeline 验证各具名输出之间的清理。七个新增测试文件共通过 120 项。

依赖锁、版本、Ruff、格式、类型和文档检查通过。快速套件通过 2,874 项，排除 21 项。
本地全量套件通过 2,895 项，用时 257.69 秒，无跳过。保留 9 条已有的 SQLite WAL 版本警告
和 1 条空选区警告。构建用例使用本机依赖缓存。

[使用指南](../../formation_and_feedback.zh-CN.md) 的三个示例均已运行。事件示例采用含缺测的合成分支。
另用 Gadget3 首晕中的 3,403 颗恒星和 4,410 个气体粒子核对跨测量的一致性。
近 100 Myr 的形成率为 76.96 M☉/yr，在时间分箱、空间分箱和质量负载的分母中一致。
气体瞬时形成率为 80.32 M☉/yr。两种气体测量的积分光度一致，使用人为指定的数密度
与常数能段系数，仅验证积分。氧柱密度测试检验元素质量守恒。本次没有下载其他模型数据。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #76](https://github.com/wx-ys/pynbody-extras/pull/76) merged on 2026-12-20 at [`200f506`](https://github.com/wx-ys/pynbody-extras/commit/200f506413780552125820246494bf045e6f99f2).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
