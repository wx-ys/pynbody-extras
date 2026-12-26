## 2026-12-16 · BUG-0021 · Review / 待审核

[English](en.md) · [中文](zh-CN.md)

### Reproduction and repair / 复现与修复

Four numerical regressions first failed on exact symmetry. Accepting small skew exposed a second failure on a float32 tensor with a zero principal moment. The averaged tensor had a moment of about −5.96 × 10⁻⁸. The solver now allows the measured correction when testing for a small negative eigenvalue. All 22 inertia tests pass.

最初四个数值回归用例因严格对称判断而失败。允许微小偏差后，单精度零主惯量用例又暴露出一个问题，对称化后出现了约 −5.96 × 10⁻⁸ 的主惯量。判定微小负值时已计入实际修正量的上界。惯量测试 22 项全部通过。

Direct reflection reproduced missing names including `Mapping`, `SimSnap`, `RunOptions`, `Param` and `ArrayLike`. Eight runtime inspection tests now pass, including fresh processes for detached tables, tree drawing and ID matching. The layer tests pass without changes to the deferred cycle inventory or startup rules.

直接反射复现了缺少 `Mapping`、`SimSnap`、`RunOptions`、`Param` 和 `ArrayLike` 等名称的问题。8 项运行时解析测试通过，其中离线表格、并合树绘图和 ID 匹配由独立进程验证。分层测试通过，原有延迟导入环清单和启动规则保持不变。

### Verification / 验证

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -m pytest -q tests/test_inertia.py tests/test_galaxy_runtime_hints.py tests/test_package_layers_contract.py tests/test_layering_contract.py
.\.venv\Scripts\python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.\.venv\Scripts\python.exe -m ruff check --no-fix pynbodyext tests/test_inertia.py tests/test_galaxy_runtime_hints.py
.\.venv\Scripts\python.exe -m mypy pynbodyext
.\.venv\Scripts\python.exe scripts/check_docs.py
.\.venv\Scripts\python.exe -m pytest -m "not data and not slow" -q -rs
uv run --no-sync --with pandas==3.1.2 --default-index https://pypi.org/simple python -m pytest -q -rs --tb=short
```

A separate check used 600 rotated tensors across six precision and scale combinations. All retained the input, gave right-handed axes and reconstructed the averaged tensor to within 10⁻¹⁴ of the chosen scale. All rejected a larger injected skew. The signature keys for InertiaTensor, PrincipalAxes and RadialMassFlux matched main.

独立检查覆盖 6 种精度和尺度组合的 600 个旋转矩阵，输入均保持不变，主轴均为右手系，回构误差均小于选定尺度的 10⁻¹⁴，注入明显不对称偏差后均被拒绝。InertiaTensor、PrincipalAxes 和 RadialMassFlux 的签名键与主线一致。

Windows, Python 3.11.15, pynbody 2.8.0. The focused run passed 46 tests. The fast run passed 2435 tests with seven optional pandas skips and 12 deselections. With pandas enabled, all 2454 tests passed in 252.40 seconds. One existing ParamSum empty-selection warning remains. Version, lock, Ruff lint, mypy across 156 modules and documentation checks passed.

Windows 环境下，专项测试通过 46 项。快速测试通过 2435 项，跳过 7 项可选 pandas 测试，排除 12 项。启用 pandas 后全量通过 2454 项，用时 252.40 秒，保留一条已有的 ParamSum 空选区警告。版本、依赖锁、Ruff 静态检查、156 个模块的 mypy 和文档检查均通过。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #67](https://github.com/wx-ys/pynbody-extras/pull/67) merged on 2026-12-17 at [`66e8529`](https://github.com/wx-ys/pynbody-extras/commit/66e8529a2f2a958f59faba7a837b1c308a9a6263).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
