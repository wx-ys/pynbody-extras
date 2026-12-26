## 2026-12-21 · FEAT-0047

State is review. [ADR-036](../../adr/0036-deposition-and-catalogue-reductions.md)
records the proposed implementation for human review. Baseline `127a3ad`
contains the first two rounds of measurement optimizations.

### Red to green

The initial 10 deposition, nine clump and six chunk tests failed on missing
native dispatch. The first catalogue tests observed 96 assignments where
one bounded batch was expected. Four periodic deposition tests then exposed
a seam traversal error. Adversarial tests identified strong cancellation in
signed 3D deposits and underflow in the product of the kernel and cell volume.
Replay the original reference in these cases. A mixed unaligned and aligned
stream with values [5, 11] initially returned a stale mean of 5. Updating the
same accumulator arrays across the fallback boundary restored mean 8 and
population variance 9. All regressions now pass.

### Performance

Run [the benchmark](en.md#reproduction) in both orders with the same
interpreter, a single OpenMP and BLAS thread and one warm-up per process.
The table gives the median of ten public calls per revision, five per order.
Input loading is excluded. The separate traced peak is the larger of two
untimed tracemalloc samples. It includes Python and traced NumPy allocations.
It excludes untracked C++ buffers and does not measure process RSS.

| Workload | Before ms | After ms | Speedup | Before MiB | After MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3D SPH mass | 171.749 | 14.321 | 11.99× | 18.277 | 2.509 |
| Periodic 2D SPH velocity | 187.220 | 16.656 | 11.24× | 23.417 | 1.545 |
| Single-level FoF | 167.720 | 19.335 | 8.67× | 1.533 | 0.697 |
| Periodic three-level FoF | 284.397 | 35.711 | 7.96× | 2.465 | 1.608 |
| Periodic correlation | 61.062 | 13.936 | 4.38× | 0.178 | 0.636 |
| Red fraction with 64 jackknife regions | 748.813 | 17.812 | 42.04× | 0.219 | 1.032 |
| Weighted red fraction with 64 regions | 731.797 | 30.188 | 24.24× | 0.203 | 1.235 |
| Chunked velocity profile | 62.834 | 23.807 | 2.64× | 8.921 | 3.476 |

- A synthetic sample of 20,000 particles uses a 32³ mass grid and a 64²
  periodic velocity map. The input masses sum to the deposited mass and
  to the velocity denominator within 1e-13 relative tolerance. The 2D map
  and weights matched exactly. For 3D mass and density the maximum relative
  difference on nonzero cells was 6.64e-16 or less.
- The same sample produced 521 groups in the isolated run and 2,693 across
  the three periodic thresholds. Labels, sizes, levels, parents and leaves
  matched exactly. The largest relative mass change was below 3e-16.
- The catalogue contains 2,000 objects and 8,253 unordered pairs over ten
  separation bins. All pair statistics, weighted and unweighted red fractions,
  jackknife replicates and errors matched exactly. Batching raises traced
  peak allocations by about 0.5 to 1.0 MiB in these examples. A single dense
  primary row can exceed the 8,192-candidate target.
- The Gadget profile used 32,768 rows per block. Of 172,924 particles, 87,827
  were selected on a 128² grid. Counts, total weights, vector sums, weighted
  sums, means, M2, variances and standard deviations matched exactly.
- Repeated all eight cases from an exported source tree without the local
  extension. All 65 stored outputs and unit labels matched the baseline exactly.

### Additional snapshot check

Compared 56,557 gas particles from `testdata/gadget1.snap` using 24 cells per
axis over [−10, 10] in snapshot coordinates. The 3D mass deposit and the 2D
mass-weighted velocity map each conserved the selected mass. There were
14,608 and 11,727 unresolved kernels respectively, handled by CIC.
Maximum relative mass difference among nonzero cells was 5.48e-16 or less.
Velocities and weights matched exactly. A strided sample of 8,080 gas particles
yielded the same 119 groups at linking length 0.15, including labels and masses.
Input positions, masses, velocities and smoothing lengths were unchanged.

### Verification

Windows x64, MSVC 19.44, Python 3.11.15, pynbody 2.8.0, NumPy 2.3.5 and SciPy
1.16.3. All 162 focused tests passed. The full suite passed all 4,105 tests in 215.89 s with nine SQLite WAL warnings and one empty-selection warning. Ruff, both mypy modes, the offline
lock check, distribution versions, documentation and MSVC standalone gravity
tests passed. A clean core-only installation without SQLAlchemy exposed all
seven measurement bindings. Linux and macOS remain unverified in this run.

### 中文记录

本轮保留守恒沉积的逐粒子归一、周期最小镜像、漏采时的 CIC 分配、FoF 层级标签和
中心矩合并顺序。二维沉积复用 pynbody 投影核采样，FoF 复用独立树的粒子排列。
目录统计继续用 SciPy 的周期树，分批归约减少重复分箱。表中为相同环境正反两轮
共十次完整调用的中位数。目录统计用更多临时数组换取速度，峰值仅含 tracemalloc
可见分配。Gadget 实际气体样本的质量守恒，二维速度和权重完全一致。无扩展时
65 个输出和单位标签均与基线一致。架构决定待人工复核。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #87](https://github.com/wx-ys/pynbody-extras/pull/87) merged on 2026-12-21 at [`90be41e`](https://github.com/wx-ys/pynbody-extras/commit/90be41e757fc3e766ffa7be5eac99e2bc7fe959f).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
