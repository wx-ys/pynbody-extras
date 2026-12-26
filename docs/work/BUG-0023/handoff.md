## 2026-12-21 · Windows x64 · BUG-0023

[English](en.md) · [中文](zh-CN.md) · [Numerical checks](verify.py)

### Reproduction and decision

On 039c72d all 17 tree regressions failed against the old extension. With
two unit masses at x = ±1, the target at z = 10 and θ = 0.7, setting Plummer
lengths to 40 left the computed potential at −0.2. The corrected potential
is −2/√1701 and the z acceleration is −20/(1701)^(3/2), in solver units.
Both match the analytic result to relative tolerance 1e−14. Direct C++
checks also exposed stale maxima at the root and within the tree.

Compute candidate node maxima from the incoming vector before replacing
either field. Addition, replacement and removal now use the same bounds
as tree construction. Length validation and allocation precede mutation.
The existing binding lock protects the update. No mass or multipole
calculation is needed. A new Python Gravity is still required when
changing the sources of that higher-level object.

The original nine SPH cases and two further size and index cases failed
on the old Windows build. Two equal-weight particles at −1 and 5 km/s
with smoothing lengths 2^65 gave NaNs instead of 3 km/s in every cell
of both test grids. A separate large logical grid returned cell numbers
off by 2^32. Compare the floating boundaries with the slab limits first.
Only interior indices require a cast. Derive local numbers with 64-bit
strides and check extents, pair counts and offsets before the parallel
fill. A final volume case exercises a stride of 2^32, an empty slab and
invalid or unrepresentable geometry.

### Independent verification

From the repository root, build the extension from this revision, then run

```powershell
python -m pytest -q tests/test_tree_softening_updates.py tests/test_scatter_support.py
python docs/work/BUG-0023/verify.py
```

- The second command takes every 41st gas particle of the Gadget fixture,
  rescales the coordinates and masses, and compares four-thread updates
  against single-thread rebuilds. All 96 outputs from 1,380 sources,
  1,099 targets, two kernels, three multipole orders and four successive
  softening settings matched byte for byte at θ = 0.7.
- For 20 external points at θ = 0, the Plummer and unsoftened results
  matched independent NumPy direct sums. Maximum absolute error divided
  by maximum absolute reference value was at most 3.29e−15 over both
  observables. This is a check of leaf evaluation, not an accuracy bound
  on approximate tree traversals.
- Enumerating cells by their physical faces produced the same 12,911
  ordered cell IDs, particle values and weights over 200 seeded 2D and 3D
  grids. Both public dispersion maps matched the NumPy fallback exactly.
  This fixes cell-index overflow. Kernel normalization remains subject
  to the floating-point range of the physical lengths.
- Reran [the ordinary workload comparison](../FEAT-0049/compare.py) with
  one OpenMP thread against the recorded 039c72d signatures. All 336
  output arrays still matched in shape, dtype, units and bytes.
- The 159 focused checks passed with OpenMP. A fresh source distribution
  also built a wheel with PYNBODYEXT_OPENMP=0. All 29 new tests passed
  against that extracted serial wheel. MSVC C++17 standalone gravity
  tests passed with and without OpenMP. Linux and macOS were not run.
- All 4,207 Python tests passed in 254.74 seconds on Windows with two
  OpenMP threads, including the fast subset. Nine SQLite WAL warnings
  and one empty-selection warning remain. The distribution version,
  offline lock, Ruff, both mypy checks and documentation checks passed.

### 中文记录

旧版复现了树节点软化上界失效、极端核支撑漏格和大网格编号溢出。修复后更新树与新建树的
96 个结果逐字节一致。关闭树近似时，独立直接求和对照的最大归一化误差小于 3.29e−15。
逐格核对的 200 组网格中，12,911 个配对的编号、粒子值和权重全部一致。常规负载的
336 个输出与历史记录相同。Windows 全量 4,207 项通过，另用串行构建验证了新增的 29 项。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #90](https://github.com/wx-ys/pynbody-extras/pull/90) merged on 2026-12-21 at [`61a7cbe`](https://github.com/wx-ys/pynbody-extras/commit/61a7cbe719690a22ba4bd3000da299109084b16c).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
