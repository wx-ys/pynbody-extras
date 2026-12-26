## 2026-12-20 · FEAT-0046

State is review. The architecture decision in [ADR-035](../../adr/0035-projection-kernels.md)
awaits human review. The baseline is the merged phase-one tree at `1f677a5`.

### Red to green

Before implementation the binding probe and all seven initial native grid
cases failed on the missing dispatch. The six initial PPV cases exposed a
missing binding and the outside-pixel sentinel. Both light-cone cases lacked
the batch path. Later tests identified implicit copies in SimArray construction
and the mass reader. Explicit views and direct output wrapping now pass the
memory-sharing assertions for compatible buffers.

Two numerical tests exposed differences that ordinary positive grids hide.
At a 1e12 offset the variance of order-one fluctuations changed by up to 8.37e-8.
For equal-length cells with values [1e20, 1, -1e20] the compensated integral
was 1 while the original ordered dot product returned 0. Selective replay
now matches both reference cases, including cancellation confined to weights
and proper-length scaling in a light-cone shell. A neighbouring unaffected
ray remains on the native path.

### Measurements

Windows x64 with MSVC 19.44, CPython 3.11.15, NumPy 2.3.5, SciPy 1.16.3 and
pynbody 2.8.0. Run [the benchmark](en.md#reproduction) in both orders, with
one warm-up and five timings per process. Report the combined median of ten
public calls per revision. OpenMP and BLAS were limited to one thread. Snapshot
I/O and input construction were excluded. The PPV call includes spatial binning.
Peak MiB is the larger of two separate untimed tracemalloc measurements. It
includes traced NumPy allocations and returned arrays. It excludes untracked
C++ buffers and does not measure process RSS.

| Workload | Before ms | After ms | Speedup | Before MiB | After MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off-axis grid | 481.689 | 31.514 | 15.28× | 1.589 | 0.729 |
| Periodic weighted grid | 657.386 | 79.220 | 8.30× | 3.590 | 0.730 |
| Two-shell light cone | 252.022 | 36.135 | 6.97× | 4.105 | 0.216 |
| PPV, zero width | 38.124 | 31.284 | 1.22× | 18.770 | 8.914 |
| PPV, 20 km/s Gaussian | 1155.487 | 473.242 | 2.44× | 25.665 | 10.908 |

The nonuniform 64³ field uses float32 samples in z,x,y order. Each 64² map
uses the same [1, 2, 3] direction. The periodic case adds missing cells and
float64 weights. The 32² cone uses two periodic shells, a proper path, and
the same missing cells. All units and NaN locations matched. Maximum relative errors for
nonzero reference entries were 9.61e-16 or less for the off-axis grids and
6.18e-16 or less for the light cone. The largest absolute difference for
the cone was 1.86e-9 K kpc in the path integral.
Both maxima and first peak depths matched exactly in these inputs.

For `gadget1.snap`, 87,827 of 172,924 particles landed on the 64² grid.
All 128 channels over ±400 km/s, spatial bins and units were identical for
both widths. The same five comparisons also passed in a separate source tree
without the local extension. All 62 stored arrays and unit labels then matched exactly. An additional thermal check used 56,557 gas
particles and an 8,080-particle strided subset with specific internal energy
as a test weight. Both cubes with nonuniform velocity edges matched exactly.
The source mass, velocity, position, temperature and internal energy fields
were unchanged. The snapshot lacks ionization fractions, so pynbody used
its approximate temperature model for both revisions. This checks numerical
agreement only.

### Verification

All 4,064 tests passed on the final source and binary in 217.02 s with
nine SQLite WAL warnings and one empty-selection warning. The projection
and adjacent tests passed (81 tests), as did 46 PPV, bin and layering tests
after the read-only weight change. Ruff, both mypy passes, distribution
versions, the offline lock check and documentation checks passed. The
standalone gravity tests passed on MSVC with OpenMP. A separate core-only
installation without SQLAlchemy exposed all four measurement bindings.
Linux and macOS remain unverified in this run.

Windows equivalents used the project environment with UTF-8 enabled.

```sh
uv run --offline --no-sync --with setuptools --with wheel python -X utf8 setup.py build_ext --inplace
python -X utf8 -m pytest -q --tb=short -p no:cacheprovider
python -X utf8 -m ruff check --no-fix pynbodyext
python -X utf8 -m mypy pynbodyext tests/typing/bin_fields.py
python -X utf8 -m mypy --config-file= --follow-imports=silent --ignore-missing-imports --warn-unused-ignores tests/typing/bin_fields.py
python -X utf8 scripts/sync_distribution_versions.py --check
uv lock --check --offline
python -X utf8 scripts/check_docs.py
```

### 中文记录

表中为同一台 Windows 主机正反两轮共十次完整调用的中位数。峰值来自独立的
tracemalloc 采样，不包含未追踪的 C++ 缓冲区。斜投影及光锥使用合成网格，
PPV 使用 Gadget 快照。两种线宽的全部通道、单位、网格峰值和峰值深度均与基线
逐元素相等。热展宽对照也通过，温度沿用 pynbody 对电离状态的近似处理。
大背景上的微小方差与正负项强抵消会按原有 NumPy 顺序重算相应射线。
保留逐段记录、自适应网格和无扩展回退路径。架构决定待人工复核。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #86](https://github.com/wx-ys/pynbody-extras/pull/86) merged on 2026-12-20 at [`127a3ad`](https://github.com/wx-ys/pynbody-extras/commit/127a3adff9d00f310e5a8695547eb0c7822501b1).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
