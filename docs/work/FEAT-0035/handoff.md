## 2026-12-20 — Local verification / 本地验证

The first focused runs failed to import the missing gas helpers, calculators
and event functions. The combined pipeline initially failed to import the
public projection API. A regression with two databases and identical tree
coordinates then failed because the foreign tree was accepted. Stored
trees now retain the database namespace and project alongside their
existing version information, even after closing the database.

The five new test files cover 79 cases. They check units and cosmological
scaling, phase and pixel boundaries, signed velocities, constant-emissivity
normalization, ID order, repeated cycles, gaps, missing endpoints,
cross-database identity, recipe replay and detached results.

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

The version, lock, documentation, lint, format and type checks passed.
The fast suite passed 2,757 tests with 18 deselected. The full suite
passed 2,775 tests in 208.79 s without skips. Nine existing SQLite
WAL warnings and one empty-selection warning remained. The build tests
used the local machine's dependency cache.

The two [guides](../../gas_and_histories.md) have identical Python
examples. All three ran locally, using a temporary branch database for
the last one. A separate pipeline on all 4,410 gas particles of the first
Gadget3 test halo recovered the same total band luminosity by multiplying
the integrated emission measure by the constant coefficient and by summing
the 32 by 21 pixel map. The number densities and coefficient were controlled
inputs. The check validates the integration only. The
multi-output recycling and merger cases use synthetic histories.

新增模块及公开导入最初缺失。用两个数据库构造同名、同版本、坐标相同的树后，
测试还发现原先会接受来自另一数据库的树。现在即使关闭数据库，存储树仍保留数据库标识和项目，
并合比较时会同时核对来源、版本和主分支。五个测试文件新增 79 项回归。

依赖锁、版本、文档、代码风格、格式和类型检查通过。快速测试通过 2,757 项，
排除 18 项。全量测试通过 2,775 项，用时 208.79 秒，无跳过。保留 9 条既有 SQLite WAL
版本提示和 1 条空选区提示。构建测试使用本机依赖缓存。

[中英文指南](../../gas_and_histories.zh-CN.md) 的三个示例均已在本地执行，并合示例使用临时分支数据库。
另用 Gadget3 测试数据第一个晕的全部 4,410 个气体粒子，将 32 × 21 像素的投影总光度
与剖面积分发射量乘以能段系数进行对照，结果一致。电子和氢核数密度及发射系数人为指定，
只验证积分过程。跨快照物质循环和并合用合成历史验证。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #75](https://github.com/wx-ys/pynbody-extras/pull/75) merged on 2026-12-20 at [`e267b4d`](https://github.com/wx-ys/pynbody-extras/commit/e267b4dab6c77514f7905b2dc1e27853956a7500).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
