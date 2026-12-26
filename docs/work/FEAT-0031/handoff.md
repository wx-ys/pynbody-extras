# FEAT-0031 · Handoff / 交接记录

## 2026-12-16 · Scope

The five requested capabilities share existing entry points. The decision in the [specification](en.md#decision) covers the read-only StudyTable extension. Reviewers should check timeline tie handling, exact membership counts, the measurement frame and the M20 cutoff convention.

五项功能均沿用现有入口。[设计决定](zh-CN.md#设计决定) 记录了 StudyTable 的只读扩展。请重点检查等距红移、精确选区计数、测量参考系和 M20 截断约定。

## 2026-12-16 · Implementation and verification

Initial tests failed on missing alignment, particle budgets, inertia, image measurements and merger-tree plotting. All 67 cases in the five new suites pass. The existing type-hint contract collects three additional image API cases. Follow-up failures covered decimal redshift ties, an overflowing input, a prefetched row after database close, negative roundoff in a zero principal moment, incorrect physical units, reversed image axes and pixel ties at exactly 20%. Image kernels depend only on numerical and unit utilities. The original import-cycle inventory and all existing tests remain intact.

- [Alignment](../../../tests/test_study_redshift.py) retains original receipts across databases. A separate Python process loaded both exported tables, paired their masses and confirmed that it did not import SQLAlchemy.
- [Batches](../../../tests/test_study_particle_batches.py) use registered counts without particle IO. A synthetic eight-halo check used sizes 6000, 4500, 3000, 2200, 1500, 1200, 1000 and 600. With four rows per batch the totals were 15700 and 4300. With an 8000-particle budget they were 6000, 7500, 5900 and 600. Manual calculations retained input order and values. Each pass with a particle cache had one miss and seven hits.
- [Inertia](../../../tests/test_inertia.py) agrees with a direct sum on 512 Gadget particles. Principal moments survive rotations. A shared Pipeline restores the original positions.
- [Morphology](../../../tests/test_plot_image_morphology.py) agrees with analytical flux maps, including uneven spatial bins and mixed length units. Pairwise Gini and independent bright-pixel selection also agreed on 240 random masks with three image orientations or scalings each. [Tree tests](../../../tests/test_plot_merger_tree.py) cover sparse 64-bit IDs, skipped snapshots, truncated links, stored trees and a 1501-node branch.

新增接口最初均未实现。五个新测试文件中的 67 个用例及已有类型契约自动收集的 3 个新用例均通过。回归用例覆盖红移等距与溢出、数据库关闭后的预读行、零主惯量的舍入误差、错误量纲、反向坐标和恰好达到 20% 时的并列像素。原有测试与导入循环清单保持不变。

独立进程加载两份导出表并完成对齐，未导入 SQLAlchemy。8 个合成晕每批最多 4 行，增加 8000 个粒子的预算后，最大批次由 15700 降至 7500。两次运行的顺序和数值相同，均只加载一次快照。惯量在 512 个 Gadget 粒子上与直接求和一致。形态指标通过解析图像检验，并合树覆盖稀疏编号、缺口、截断和深分支。

## Reproduce on Windows

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.\.venv\Scripts\python.exe -m ruff check --no-fix pynbodyext
.\.venv\Scripts\python.exe -m mypy pynbodyext
.\.venv\Scripts\python.exe scripts/check_docs.py
.\.venv\Scripts\python.exe docs/galaxy_quickstart.py
.\.venv\Scripts\python.exe -m pytest -m "not data and not slow" -q -rs
uv run --no-sync --with pandas==3.1.2 --default-index https://pypi.org/simple python -m pytest -q -rs --tb=short
```

Windows, Python 3.11.15, pynbody 2.8.0. The fast suite passed 2361 tests with seven optional pandas skips and 12 deselections. The full suite passed all 2380 tests in 266.03 seconds. One existing ParamSum empty-selection warning was emitted. Version and lock checks, Ruff, mypy across 156 modules, documentation checks and the [runnable example](../../galaxy_quickstart.py) passed.

Windows 快速测试通过 2361 项，跳过 7 项可选 pandas 测试，排除 12 项。全量测试 2380 项通过，耗时 266.03 秒，出现一条已有的 ParamSum 空选区警告。版本同步、依赖锁、Ruff、156 个模块的 mypy、文档检查和可运行示例均通过。

## 2026-12-21 — Example location

[TASK-0012](../TASK-0012/en.md) moved the runnable example referenced above to
[examples/compare_galaxies.py](../../../examples/compare_galaxies.py).
Run `uv run --no-sync python examples/compare_galaxies.py` from the repository root.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #66](https://github.com/wx-ys/pynbody-extras/pull/66) merged on 2026-12-16 at [`1eb3682`](https://github.com/wx-ys/pynbody-extras/commit/1eb3682db9a17208ea6c2256f963ac148fa18227).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
