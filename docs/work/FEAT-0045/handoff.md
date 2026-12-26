## 2026-12-20 — Windows x64 · FEAT-0045

Review requested for [ADR-034](../../adr/0034-particle-measurement-kernels.md).
Compare the same Python 3.11.15 environment with NumPy 2.3.5, SciPy 1.16.3,
pynbody 2.8.0 and the optional extension built using MSVC 19.44.

### Initial failures and fixes

- The old extension lacked both measurement bindings. The new bin tests initially
  reported three failures and four errors, and the selector tests failed four times.
  Rebuilding the optional module enabled both paths. Added direct reference checks,
  malformed-array tests and coverage for older or missing bindings.
- The old velocity walk did not call `pair_blocks`. Verify a private tree, bounded
  reusable blocks, borrowed positions and untouched SPH state. Compare every
  accepted velocity moment against independent all-pairs sums.
- The initial percentile implementation changed the sign of zero in three cases.
  Negative-zero inputs now use NumPy. With MSVC `/arch:AVX2 /fp:contract`,
  p10 of [−1e14, 9e14] gave 0.005551115123125783 instead of zero for both
  weighting modes. Rounding the product separately restored zero in both.
- The column ownership test initially rejected the unknown `readonly` keyword.
  Matching float64 velocity and mass columns now share memory through read-only
  views for these consumers. Converted data and writable consumers stay independent.

### Timings

[Run instructions](en.md#reproduction) · [复现方法](zh-CN.md#复现)

Compare `0fd87a8` with the new kernels in separate processes. Run baseline then
candidate, then reverse the order. Each case discards one warm-up per process.
The table gives the median of ten timed calls in milliseconds with single-threaded
BLAS, OpenMP and pair walking. Disk reads and imports are excluded. Each row is
timed separately, so overheads cannot be inferred by subtracting rows. The first
candidate used the isolated core build, the second the same binary in the checkout.

| Operation | Before (ms) | After (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Median query | 504.829 | 1.641 | 307.65× |
| Grid and median | 561.221 | 23.835 | 23.55× |
| Mass-weighted median query | 1180.458 | 2.214 | 533.12× |
| Grid and mass-weighted median | 989.918 | 26.203 | 37.78× |
| Isolated candidate pairs | 208.429 | 27.455 | 7.59× |
| Isolated velocity structure function | 248.258 | 57.925 | 4.29× |
| Periodic candidate pairs | 231.063 | 41.111 | 5.62× |
| Periodic velocity structure function | 289.736 | 77.122 | 3.76× |
| One spherical membership step | 1.838 | 0.521 | 3.53× |
| Major-axis ellipsoid profile | 287.963 | 80.038 | 3.60× |
| Equal-volume ellipsoid profile | 377.915 | 90.431 | 4.18× |

- The Gadget snapshot has 172,924 particles. A fresh 128 × 128 grid includes
  87,827 particles and 14,034 occupied bins. Both velocity median maps,
  units and empty cells matched exactly. SPH quantiles are out of scope.
- The 20,000-particle synthetic cloud gave 168,683 isolated and 180,335 periodic
  pairs in 12 separation bins. Counts matched exactly. The maximum relative
  difference among the three moments was 4.43e-15. Candidate timings include
  building each tree. The new generator also supplies displacements.
- Six shells on 50,000 synthetic stars took 99 major-axis and 126 equal-volume
  iterations. Two and four shells respectively reached the 25-iteration cap in
  both revisions. Counts, iterations, flags, axes, ratios and NaNs matched exactly.
- Separately compared 40 arrays against the baseline using 16,367 Gadget stars for
  profiles and a fixed 2,000-star indexed subset for percentiles and velocity pairs.
  Both native and local-extension-free runs agreed. Maximum relative difference
  in the velocity moments was 7.29e-15 or less. Source positions, masses and
  velocities were unchanged. These are single-host results.

### Verification

The first suite reported a stale work-item index. Regenerated it and reran the
full suite on the final binary. All 4,044 tests passed in 216.56 s with nine
SQLite WAL warnings and one empty-selection warning. Ruff, both mypy passes,
distribution versions, the offline lock check and documentation checks passed.
The Windows host uses the Makefile's individual Python commands and MSVC
with OpenMP for the standalone gravity tests (all passed). An isolated offline
core installation without SQLAlchemy exposed both new bindings and passed the
native installation probe. Linux and macOS have not been tested in this run.

### 中文记录

普通分位数按箱独立累计。负零和融合乘加的回归用例均已修正。速度结构函数复用
pynbody 的独立树，保持周期位移和半开分箱。椭球拟合仍使用加权薄 SVD。
上表为正反顺序两轮共十次计时的中位数，网格构建和查询按行独立计时。
两种椭球定义分别有两个和四个壳达到迭代上限，优化前后的状态和数值一致。
另用真实 Gadget 恒星样本对照有无本地扩展的结果，速度矩最大相对差小于
7.3e-15，其余对照数组一致。更新工作项索引后，最终版本在 Windows 上全量通过
4,044 项测试，独立 core 安装和原生引力测试通过。尚未验证 Linux 和 macOS。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #85](https://github.com/wx-ys/pynbody-extras/pull/85) merged on 2026-12-20 at [`1f677a5`](https://github.com/wx-ys/pynbody-extras/commit/1f677a57e28ae36c4e0dad809fb0e4276affd3aa).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
