## 2026-12-21 — Codex on Windows x64

Ready for review against `90be41e`. See [ADR-037](../../adr/0037-bin-assignment-and-direct-gravity.md).
The two tests observing copies of axis indices failed on the baseline for
partially and fully included particles. The other nine new Python cases
passed. The new native scheduling test first failed to compile because
`direct_target_threads` was absent. All these cases now pass.

### Reproduction

Build the extension separately in each checkout. Use the same Python
environment and preload pos, mass, vel and rxy from `testdata/gadget1.snap`.
Time the calls below after one warm-up per case. Use fresh processes in
baseline, candidate, candidate, baseline order, with five samples per
process. Hold BLAS at one thread. Set OMP_NUM_THREADS to 1, 4 or leave
it unset. Measure bins only with one thread. Times below are medians of ten
complete calls per revision, excluding disk reads. The peak is the larger of
two separate tracemalloc measurements and excludes untracked native buffers.

```python
import numpy as np
import pynbody
from pynbodyext.calculate import Bin1D
from pynbodyext.gravity import calculate_acceleration, calculate_potential
from pynbodyext.properties import RotationCurve

s = pynbody.load("testdata/gadget1.snap")
for key in ("pos", "mass", "vel", "rxy"):
    s[key]
    s.gas[key]
for b in (0.25, 10, 500, 5000):
    grid = Bin1D("x", -b, b, 128) @ Bin1D("y", -b, b, 128)
    grid(s)
    if b == 10:
        grid(s)["vz.p50"]
radial = Bin1D("rxy", 0, 5000, 128)
radial(s)
for n in (32, 64):
    curve = RotationCurve(Bin1D("rxy", 0, 10, n), method="midplane", softening="0.1 kpc")
    curve(s.gas)
pos = np.random.default_rng(602).uniform(-10, 10, (512, 3))
for n in (8, 128, 511, 512):
    calculate_acceleration(s.gas, positions=pos[:n], method="direct")
calculate_potential(s.gas, positions=pos[:128], method="direct")
```

### Bin assignment on 172,924 particles

| Case | Included | Before ms | After ms | Speedup | Peak MiB before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| xy ±0.25 | 287 | 11.21 | 7.34 | 1.53× | 7.20 → 4.48 |
| xy ±10 | 87,827 | 21.11 | 15.00 | 1.41× | 8.71 → 4.61 |
| xy ±10 with vz median | 87,827 | 23.92 | 15.65 | 1.53× | 8.71 → 4.61 |
| xy ±500 | 168,782 | 25.96 | 16.75 | 1.55× | 12.42 → 7.08 |
| xy ±5000 | 172,924 | 22.33 | 13.18 | 1.69× | 12.61 → 4.48 |
| rxy | — | 13.76 | 6.94 | 1.98× | 9.60 → 3.00 |

### Direct gravity on 56,557 gas sources

All columns show milliseconds before → after. The 8 and 512 target cases
are controls with unchanged worker counts.

| Case | 1 thread | 4 threads | OpenMP default |
| --- | ---: | ---: | ---: |
| Midplane, 32 radii | 49.81 → 50.22 | 53.25 → 29.12 | 49.32 → 31.53 |
| Midplane, 64 radii | 82.94 → 84.05 | 86.02 → 40.17 | 85.49 → 43.62 |
| Acceleration, 8 | 2.20 → 2.19 | 2.40 → 3.19 | 2.41 → 3.71 |
| Acceleration, 128 | 22.61 → 22.98 | 22.49 → 10.52 | 21.96 → 10.94 |
| Acceleration, 511 | 87.23 → 85.32 | 87.19 → 28.58 | 86.70 → 37.94 |
| Acceleration, 512 | 86.33 → 86.50 | 31.38 → 33.91 | 27.39 → 33.84 |
| Potential, 128 | 17.78 → 17.53 | 21.16 → 7.00 | 19.86 → 8.64 |

Single-thread timings changed by about 2% or less. Some controls were
slower in a sequence that includes parallel work. To check order effects,
repeat in reverse process order with 8 and 512 targets first, then 128 and
511, then 8 and 512 again. At the OpenMP default the first controls took
2.28 → 2.56 and 29.47 → 29.53 ms. The repeated controls took
2.21 → 2.66 and 27.42 → 30.03 ms. The cost of an isolated small query
can rise and varies between runs.

Time one direct acceleration call followed immediately by one or twelve
8-target calls as a single unit. An initial policy scaling to the OpenMP
limit on this 16-logical-CPU host regressed the 128 + 12 × 8 case from
51.58 to 58.57 ms. That observation motivated the four-worker limit for
32–511 targets. The revised tests failed twice on the first policy and
pass with the cap. The table gives fresh baseline and final timings in ms.

| First target count | 8-target calls | 4 threads | OpenMP default |
| --- | ---: | ---: | ---: |
| 128 | 1 | 23.80 → 11.30 | 24.47 → 10.29 |
| 511 | 1 | 87.78 → 30.51 | 87.55 → 30.43 |
| 128 | 12 | 49.94 → 38.70 | 56.58 → 39.98 |
| 511 | 12 | 113.39 → 58.83 | 121.48 → 60.74 |

### Other candidates

For SPH `vz.p50@mass` on a 64² grid spanning ±10, a single exploratory
Gadget run produced 3,203,863 particle-pixel pairs. Sorting those pairs
by pixel and reusing the ordinary C++ percentile took 352 ms against 291 ms
for the existing reduction. One pixel exceeded rtol = atol = 1e-12
(maximum absolute difference 1.31e-10). These are reduction-only times.
Leave this path unchanged. A shared gravity tree for repeated circular
velocity queries would need snapshot invalidation rules and remains deferred.

### Verification

On Windows x64 with MSVC 19.44, Python 3.11.15, pynbody 2.8.0 and NumPy 2.3.5,
the output digests agreed across revisions and tested thread settings.
These cover dtype, shape, array bytes and unit strings for the four bin
membership arrays, velocity medians, rotation curve outputs, acceleration
and potential. A separate seeded comparison matched all four membership
arrays in 2,700 one- to three-dimensional cases, including empty inputs,
read-only reversed slices, gaps, large integers and adjacent floats.

A synthetic snapshot of 8,192 sources tested 31, 32, 127, 128, 511 and
512 targets. All 36 acceleration and potential outputs with Newtonian,
Plummer and spline kernels matched the baseline exactly for requests of
1, 2, 4 and 8 threads. Source lengths were in kpc and strided targets
and per-source softenings in pc. Input positions, masses, targets and
softenings were unchanged.

All 105 focused tests passed with four OpenMP threads. The two-thread full
suite passed all 4,116 tests in 206.13 s with nine SQLite WAL warnings and
one empty-selection warning. Standalone native gravity tests passed with
and without OpenMP. Ruff, both mypy checks, offline lock, distribution
version and documentation checks passed. A clean core-only installation loaded
the native extension without SQLAlchemy. Linux and macOS were not tested here.

### 中文记录

本轮保留了 NumPy 分箱和直接引力源粒子求和顺序。表中为旧版及最终版本各十次
完整调用的中位数。分箱峰值取两次独立 tracemalloc 测量的较大值，未计入未被
跟踪的原生分配。实测分箱、速度中位数、旋转曲线、加速度及势的输出字节和单位一致。
中小批量直接引力最多用四个线程，降低混合负载的开销。单个小查询仍可能变慢，
大型多核主机的最佳线程数有待评估。SPH 加权分位数和跨快照复用引力树暂缓。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #88](https://github.com/wx-ys/pynbody-extras/pull/88) merged on 2026-12-21 at [`c67556f`](https://github.com/wx-ys/pynbody-extras/commit/c67556f8bea13050dbdfa823f94e52547d3f1267).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
