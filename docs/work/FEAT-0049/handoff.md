## 2026-12-21 · Windows x64 · FEAT-0049

[English](en.md) · [中文](zh-CN.md) · [Boundary audit and decision](../../adr/0038-native-array-ownership.md)

### Why the tests failed

- Five initial gravity tests failed on copied snapshot inputs and outputs,
  scalar expansion, and acceptance of extra mass or softening dimensions.
  Two follow-up cases reproduced the retained softening alias in reusable
  solvers. Changing the caller's array could change direct results without
  changing the cached tree. The new native buffer tests initially failed to
  compile because the view and destination APIs were missing.
- Six scatter cases exposed materialized input columns and unvalidated
  extra dimensions. A later float32 case caught promotion before the binding.
- Nine measurement cases failed on missing indexed percentile and PPV
  entry points or separate deposition and projection buffers. A follow-up
  overlapping-output test failed against the first candidate. All nine
  projection destinations are now checked before writing.

### Reproduction

Compare commit `c67556f8bea13050dbdfa823f94e52547d3f1267` and the proposed
revision in separate checkouts. Use CPython 3.11.15, NumPy 2.3.5, pynbody
2.8.0 and MSVC 19.44 with /O2 and /openmp. Build each checkout from its
own sources. Use the same script from the proposed revision for both.

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
# Set $python to the absolute venv interpreter and $work to this work-item directory.
uv run --offline --no-project --with setuptools --with pybind11 --with wheel --python $python python setup.py build_ext --inplace --force
# From the baseline checkout, then from the candidate checkout
& $python "$work/compare.py" "$env:TEMP/old.json"
& $python "$work/compare.py" "$env:TEMP/new.json" --check "$env:TEMP/old.json"
```

Use fresh processes in old, new, new, old order for each of one and four
OpenMP threads. Give each run a separate JSON output and check all seven
subsequent runs against the first. [compare.py](compare.py) loads
`testdata/gadget1.snap` from the candidate by default and verifies the
extension path. Imports, disk IO and digest calculations are outside timing.
One warm-up and five timed calls per process give ten timed calls per
revision and thread setting. No speed threshold is enforced.

### Measurements

Each time is the median in milliseconds, old → new. Speed is old time
divided by new time. Values below 1 indicate a slowdown. The last column
reports the highest traced peak in MiB over all processes for each revision,
with two separate tracemalloc runs per case. This includes tracked NumPy
allocations and excludes untracked C++ storage. Use the process experiment
below to see the native allocation cost.

| Operation | 1 thread (ms) | Speed | 4 threads (ms) | Speed | Traced MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw float64 0 | 0.657 → 0.002 | 268.14 | 0.702 → 0.004 | 195.00 | <0.001 → <0.001 |
| raw float64 1 | 1.035 → 0.280 | 3.70 | 1.092 → 0.259 | 4.21 | <0.001 → <0.001 |
| raw float64 8 | 3.089 → 1.982 | 1.56 | 3.022 → 2.358 | 1.28 | <0.001 → <0.001 |
| raw float64 128 | 38.828 → 35.200 | 1.10 | 13.803 → 15.040 | 0.92 | 0.003 → 0.003 |
| raw float32 0 | 1.278 → 0.003 | 491.63 | 1.360 → 0.003 | 425.00 | 3.052 → <0.001 |
| raw float32 1 | 1.713 → 0.297 | 5.76 | 1.527 → 0.329 | 4.65 | 3.052 → <0.001 |
| raw float32 8 | 3.637 → 2.174 | 1.67 | 3.609 → 2.337 | 1.54 | 3.052 → <0.001 |
| raw float32 128 | 37.804 → 34.886 | 1.08 | 20.920 → 13.078 | 1.60 | 3.055 → 0.003 |
| Gadget direct 1 | 1.117 → 0.381 | 2.93 | 1.579 → 0.522 | 3.02 | 1.737 → 0.011 |
| Gadget direct 8 | 2.250 → 1.478 | 1.52 | 2.666 → 2.114 | 1.26 | 1.737 → 0.011 |
| Gadget direct 128 | 22.088 → 20.031 | 1.10 | 8.154 → 6.646 | 1.23 | 1.745 → 0.014 |
| Gadget potential | 28.611 → 27.918 | 1.02 | 14.747 → 10.449 | 1.41 | 2.171 → 0.012 |
| Gadget tree | 42.344 → 43.652 | 0.97 | 48.797 → 48.537 | 1.01 | 1.745 → 0.014 |
| cached tree | 12.384 → 11.832 | 1.05 | 5.429 → 5.436 | 1.00 | 4.578 → 2.289 |
| scatter float32 | 9.991 → 8.284 | 1.21 | 6.129 → 4.558 | 1.34 | 15.658 → 11.078 |
| scatter float64 | 10.304 → 8.139 | 1.27 | 5.950 → 4.688 | 1.27 | 15.658 → 11.078 |
| xz vz.disp | 32.933 → 29.354 | 1.12 | 31.880 → 27.760 | 1.15 | 11.301 → 5.961 |
| xz vz.disp@mass | 32.567 → 28.724 | 1.13 | 30.617 → 26.057 | 1.18 | 11.301 → 5.961 |
| Gadget scatter | 138.962 → 121.303 | 1.15 | 148.600 → 131.424 | 1.13 | 55.322 → 53.365 |
| Gadget vz.p50 | 16.636 → 18.684 | 0.89 | 18.046 → 18.836 | 0.96 | 4.611 → 4.611 |
| query vz.p50 | 1.662 → 1.582 | 1.05 | 1.949 → 1.557 | 1.25 | 1.006 → 0.127 |
| Gadget vz.p50@mass | 16.724 → 17.656 | 0.95 | 17.268 → 18.238 | 0.95 | 4.610 → 4.610 |
| query vz.p50@mass | 2.269 → 1.950 | 1.16 | 2.262 → 1.957 | 1.16 | 2.011 → 0.127 |
| PPV 0.0 | 43.777 → 43.578 | 1.00 | 44.090 → 43.324 | 1.02 | 8.599 → 5.555 |
| PPV 0.1 | 180.063 → 183.815 | 0.98 | 184.104 → 191.204 | 0.96 | 10.594 → 7.542 |
| deposit | 89.339 → 87.284 | 1.02 | 93.733 → 93.086 | 1.01 | 14.773 → 5.189 |
| projection | 27.247 → 29.477 | 0.92 | 29.119 → 27.899 | 1.04 | 2.141 → 1.642 |

- Raw gravity uses 100,000 packed sources and the stated number of external
  targets. Empty targets isolate input handling. They do no gravity work.
  The first prototype dispatched on precision per pair and slowed large
  queries. The final code specializes the packed input loop and shares
  float32 source promotion across pairs of Newtonian targets.
- Gadget gravity calls include unit handling for 56,557 gas particles.
  Potential uses 128 targets and a Plummer length of 0.1 in source units.
  Tree includes construction and 128 queries. Cached tree uses 32 sources
  and 100,000 reversed targets. A four-thread setting does not force
  parallel work below the existing scheduling thresholds.
- Raw scatter uses 100,000 strided xz positions, broadcast lengths and a
  strided velocity column. The xz dispersion cases include all 128² cells.
  Gadget scatter uses 64² cells over ±10. Each rendering starts with a
  fresh SphRender over an existing grid.
- Gadget ordinary medians use 172,924 particles and a 128² xy grid over
  ±10. The query rows time fresh uncached measurements on prepared grids.
  The rows including grid construction were slower in this run, despite
  faster queries. Grid construction and its peak allocations are unchanged.
- PPV uses 200,000 synthetic float32 particles, 16 channels and widths of
  zero and 0.1 km/s. Deposition uses the same particles and a mass-weighted
  velocity field. Projection traces 128² rays through a 24³ Cartesian grid.
  Broad PPV, new tree construction, four-thread raw double gravity with
  128 targets, and single-thread projection did not consistently speed up.
  These are single-host measurements with visible run-to-run variation.

### Native memory and numerical consistency

[windows_peak.py](windows_peak.py) measures the Windows process peak
working set just before and after a single target query over one million
resident sources. Run it with `f8` and `f4` separately from each checkout in
three fresh processes per case. It warms the extension on eight particles.
The old peak increased by 32,006,144 bytes for doubles and 64,012,288 for
singles. Neither new call raised the process high-water mark in any run.
This does not imply zero allocations. The result hashes agreed between
revisions for each input precision.

Across the eight benchmark processes, 48 output arrays from 27 cases and
288 additional gravity arrays agreed byte for byte, including shapes,
dtypes and unit strings. The latter cover float32 and float64, dense and
reversed layouts, 37, 512 and 1,025 sources, three kernel choices, both
observables, self and target evaluations, and both gravity solvers. The
source snapshot columns were unchanged. Matching these workloads does not
establish bitwise identity on all compilers or every physical input.

### Verification and review notes

- All 62 new Python cases passed. The final full run passed 4,176 tests
  and hit two setup errors because the sandbox blocked the uv cache lock.
  All nine installation-contract tests passed in the offline rerun with
  cache access, including both affected cases. This covers 4,178 distinct
  tests. The warnings were nine existing SQLite WAL warnings and one
  empty selection. The earlier fast run passed 4,116 with 51 deselected.
- Standalone C++ tests passed with MSVC C++17 /O2, both serial and with
  /openmp and four threads. Ruff, both mypy invocations, distribution
  version, offline lock and docs checks passed. The Windows environment
  used the commands underlying the Makefile targets.
- A cached non-editable install still had an older extension. A fresh
  sdist → wheel build passed the isolated core installation probe without
  SQLAlchemy. Also checked the new projection, indexed percentile,
  deposition and PPV bindings. Rebuild extensions after updating sources.
  Linux and macOS have not been tested in this run.
- Two separate, pre-existing numerical edge cases remain outside these
  copy changes. The low-level Octree setter for softening lengths does
  not by itself refresh node maximum lengths. Reconstruct the tree after
  changing the source. Also, extreme SPH support in excess of the platform
  long range in cell units can overflow the existing range calculation.
  Neither case is covered by the timing claims above. The subsequent
  [BUG-0023 fix and verification](../BUG-0023/handoff.md) covers both.

### 中文记录

以 c67556f 为基线，在同一台 Windows 机器上用 1 和 4 个 OpenMP 线程分别按旧、新、新、旧
顺序运行独立进程。表中耗时为各十次调用的中位数，速度比小于 1 表示变慢。使用
tracemalloc 的峰值统计不包含未跟踪的 C++ 分配。另用进程峰值工作集复核了百万粒子
单点引力。27 组负载中的 48 个数组及另外 288 个引力数组的字节、形状、类型及单位完全
一致。单独分位数查询提速，但含建表的完整查询变慢。宽谱线 PPV 和单线程投影的内存下降，
耗时也有回退。保留求解器、树和数值回退所需的存储。完整测试中有两项打包测试被缓存
锁阻止，重新运行安装测试后，累计 4,178 项通过。旧扩展可能被缓存，更新后请重新编译。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #89](https://github.com/wx-ys/pynbody-extras/pull/89) merged on 2026-12-21 at [`039c72d`](https://github.com/wx-ys/pynbody-extras/commit/039c72d043d43916643921655c90ed39bf0fe36c).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
