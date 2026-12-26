## 2026-12-20 — Local verification / 本地验证

### Regression evidence / 回归证据

The new imports failed initially. Separate failing examples exposed sensitivity to the order of a negligible weight at a distant value, mutation of caller masks, lost units on masked fields, a missing FITS extension, a narrow SPH kernel missing every leaf center, a ray along a periodic face and unequal periodic box sizes at a large coordinate offset. The fixes use a high-weight reference for each block, preserve mask inputs and units, check the full image set, reproduce the uniform-grid fallback and test box agreement relative to side length.

首轮测试因入口缺失失败。后续回归复现并修复了极小权重离群值改变分块方差、调用方掩码被修改、带掩码数组单位丢失、FITS 扩展缺失未检出、极窄核未覆盖任何叶中心、射线沿周期面时与点采样不一致、坐标原点偏移过大时误接纳不同周期盒等问题。

### Measurements / 实测

- A 32-bin comparison on 262,101 gas rows from `cosmobox_015.hdf5` matched direct counts and weighted temperature statistics at relative tolerance 1e−12, using stored code values for position and mass. After warmup, peak allocations tracked by `tracemalloc` were 198,304 / 2,184,800 / 28,074,047 bytes for 1,024 / 16,384 / 262,101 rows per block. These figures exclude untracked native allocations. A snapshot loader can materialize a full array. Explicit HDF5 slices bound the particle reads.
- An independent FITS/WCS reader verified six image HDUs on a 3 × 4 × 5 cube, values, component order, mask, uncertainties, alternate physical and velocity coordinates. The largest absolute sky-coordinate discrepancy over 60 pixels was 5.7 × 10⁻¹⁴ degrees.
- Snapshot 103, halo 0, centered gas in a 256 kpc box with eight particles per leaf before subdivision and depth capped at eight gave 1,359 leaves and 4,884 shared face patches for 4,410 particles. The selected mass was 4.2754 × 10¹⁰ Msol. Arrays retained 404,832 bytes including topology. At the finest 1 kpc width, six uniform float64 columns alone would take 768 MiB. The adaptive grid uses variable resolution. This compares retained sizes and does not measure peak working memory.
- Synthetic shells cover periodic tiling, mixed Cartesian and adaptive grids, missing epochs and detached study provenance. No continuous multi-epoch simulation was validated. Snapshots are constant within shells, with no time interpolation, automatic spectral shifts or flux dimming.

实测 262,101 行气体的 32 箱分块统计与直接计算一致。块大小分别为 1,024、16,384、262,101 行时，可追踪的峰值分配约为 0.19、2.08、26.77 MiB。这些值不代表进程总内存。独立读回六个图像 HDU，核对物理轴、速度轴和天球坐标，后者最大绝对偏差约 5.7 × 10⁻¹⁴ 度。快照 103 的晕 0 中，4,410 个气体粒子构建了 1,359 个叶，含拓扑的常驻数组约 395 KiB。按最细尺度估算，均匀网格六列需要 768 MiB，两者的空间分辨率分布不同。光锥用合成壳层验证了周期副本、混合网格、缺帧和离线研究表的来源记录，尚未用连续多快照模拟验证。壳内冻结时刻，不自动处理光谱红移或通量暗化。

### Checks / 检查

- 92 new tests across particle blocks (32), field products (16), leaf grids (20) and light cones (24). The focused run with related contracts passed 213 tests.
- `python -m pytest -q -m "not data and not slow"` passed 3,757 with 41 deselected. The full `python -m pytest -q -rs --tb=short` passed 3,798 with zero skipped in 310.44 s. The ten existing warnings cover SQLite WAL and an empty particle selection.
- Ruff, formatting of changed Python files, mypy, lock and distribution versions passed. Both [English](../../grids_and_lightcones.md) and [Chinese](../../grids_and_lightcones.zh-CN.md) guides ran five blocks in order. No dependency or workflow changes.

新增 92 项回归，相关契约合计 213 项通过。本地快速测试 3,757 项通过，全量 3,798 项通过，零跳过。十条原有警告来自 SQLite WAL 和空粒子选择。静态检查、版本检查和中英文各五段示例通过。未改依赖与工作流。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #83](https://github.com/wx-ys/pynbody-extras/pull/83) merged on 2026-12-20 at [`1a80fad`](https://github.com/wx-ys/pynbody-extras/commit/1a80fad1b1eae73fa6777cdcede9393cc099e3d0).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
