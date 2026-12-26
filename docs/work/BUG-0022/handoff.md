## 2026-12-20 · BUG-0022 · review

Windows, Python 3.11.15, pynbody 2.8.0, NumPy 2.3.5. The baseline was 05ee218.
The implementation uses centered moments for dispersion and bin occupancy
for cumulative mass. No dependency was added.

- Ordinary statistics first failed 13 of 16 checks. A later constant-field regression caught one more rounding issue. All 19 checks now pass.
- Six initial SPH failures reproduced inaccurate local dispersions, axis ordering and empty coverage. Three more exposed scalar and slab assumptions. A zero-kernel pair with a very large finite velocity overflowed when squared. All 10 checks now pass.
- Transform and weight units initially failed 15 of 17 checks. A stored v0 measurement then demonstrated an incorrect cache hit. Including a custom transform check, all 19 checks now pass.
- A separate one-bin comparison on the first 4,096 gas velocities in Gadget3 Subfind snapshot 103 gave 125.391573 km/s in km/s and 0 after changing the input to kpc/yr. Both now agree with NumPy at 125.391573 km/s. Equal SPH neighbours at 500 and 500.1 km/s changed from 0.125 to 0.05 km/s.

Make was unavailable. The equivalent checks used the existing project environment.

```powershell
$env:PYTHONUTF8="1"
$env:OMP_NUM_THREADS="2"
$env:MPLBACKEND="Agg"
.\.venv\Scripts\python.exe -m pytest -q --tb=short tests/test_bins_moments.py tests/test_sph_dispersion.py tests/test_bins_transform_units.py
.\.venv\Scripts\python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.\.venv\Scripts\python.exe -m ruff check --no-fix pynbodyext
.\.venv\Scripts\python.exe -m mypy pynbodyext
.\.venv\Scripts\python.exe -m pytest -m "not data and not slow" -q -rs --tb=short
.\.venv\Scripts\python.exe scripts/check_docs.py
.\.venv\Scripts\python.exe -m pytest -q -rs --tb=short --durations=10
```

The final focused run passed 48 tests. Fast tests passed 2,577 with 12 deselected.
The full run passed 2,589 in 241.20 seconds, with nine SQLite WAL version warnings
and one existing empty-selection warning. The local SQL tests used SQLite.
Review eager recipe versioning and SPH memory cost before merging.

普通分箱首轮 13 项失败，随后又复现常量场的舍入误差。SPH 先复现 6 项失败，再补充
标量输入、分块和零核权重溢出。变换与加权单位首轮 15 项失败，另验证旧缓存会直接命中。
最终三组共 48 项全部通过。Gadget3 前 4,096 个气体粒子的弥散在两种输入单位下均为
125.391573 km/s，等核权双粒子的弥散由 0.125 修正为 0.05 km/s。

Windows 本机未安装 Make，按上列等价命令运行。快速测试通过 2,577 项，排除 12 项。
全量测试通过 2,589 项，耗时 241.20 秒。9 条 SQLite WAL 版本警告与 1 条空选区警告。
本地 SQL 测试使用 SQLite。请评审预计算配方版本和 SPH 额外内存成本。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #73](https://github.com/wx-ys/pynbody-extras/pull/73) merged on 2026-12-20 at [`6087a71`](https://github.com/wx-ys/pynbody-extras/commit/6087a71b09775bf136cd8010e936739794d19d2b).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
