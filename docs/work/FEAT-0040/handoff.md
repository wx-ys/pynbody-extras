## 2026-12-20 — Verification and handoff / 验证与交接

The initial regression modules could not import the pending public APIs.
Further failing tests reproduced a false interior mass and singular force at
a 19 pc bin centre, nonzero radial dispersion for a cold circular stream,
loss of units in masked columns, repeated time coordinates after conversion,
false flux from coincident facets, and rounded scale factors in point and file
units. The six focused suites passed 128 cases after the fixes. The first
full run also caught an unfinished guide link. Both guides now run all seven
blocks in order, including a shared source for surface geometry and mass flux.

Independent checks on the local simulation data covered circular speeds in
50 bins of five haloes and the jackknife error against explicit deletion.
In the first halo, 3,403 stars reproduced direct second harmonics,
inertia-based pattern speeds and radial dispersions. For 4,410 gas particles
the relative mass error after deposition, file round-trip and projection
was 4.44e-16. Independent FITS reads checked linear axes through four
dimensions with maximum endpoint discrepancy 1.42e-14. An expanding sphere
test checks flux against the actual triangulated volume, then verifies
convergence to the continuous sphere on a finer grid.

最初的回归测试无法导入新增接口。后续测试复现了 19 pc 环带中心的质量与奇异力误判、
冷旋转流的虚假径向弥散、掩码列丢失单位、单位换算后时间坐标重复、重合面片产生伪通量、
采样点和文件的单位系数舍入。修复后六组专项测试共 128 项通过。
首次全量测试还发现未完成的文档链接。两种语言的指南现已各运行七段代码，包含几何与通量
共用上游网格的例子。

本地模拟样本验证了五个晕共 50 个半径点的圆周速度，以及与逐对象删除一致的刀切误差。
首个晕的 3,403 颗恒星通过二阶 Fourier 系数、惯性矩模式速度与径向速度弥散核对。
4,410 个气体粒子经沉积、文件读写和投影后的质量相对误差为 4.44e-16。
独立读取一至四维 FITS 的线性坐标，端点最大偏差为 1.42e-14。
膨胀球面测试先核对三角网格实际体积对应的通量，再检验加密后向连续球面收敛。

## 2026-12-20 — Integration with #79 / 与 #79 联合验证

Before integration the local fast suite passed 3,304 tests and the full
suite passed 3,335. The integrated suite adds a cross-check between the
three scalar velocity component spectra and the existing kinetic energy
decomposition. All 129 new regression cases passed. Independent phase
differences at fixed membership checked 15 instantaneous pattern speeds
on simulation data. A 257 × 193 × 161 cube produced in 150 blocks gave
exact agreement with analytic values in a 3,265,416-cell cutout and its
line integral. This tests bounded reads and reductions. A global Fourier
transform still needs memory for its input and transformed array.

同步前的快速测试通过 3,304 项，全量通过 3,335 项。同步后新增三个标量速度分量功率谱和
已有动能分解的交叉测试，新增回归共 129 项通过。使用真实样本固定环带成员，前后推算
相位差，验证了 15 个瞬时模式速度。按 150 块生成 257 × 193 × 161 数据立方，
其中 3,265,416 个单元的局部读取与视线积分和解析结果完全一致。局部读取和归约可按块
执行，全局 Fourier 变换仍需为输入和变换结果预留内存。

### Final local checks / 最终本地检查

- `python -m pytest -q -m "not data and not slow"` passed 3,484 tests, with 36 deselected, in 199.82 s.
- `python -m pytest -q -rs --tb=short --durations=10 -p no:cacheprovider` passed all 3,520 tests in 226.43 s with no skips.
- Ruff lint, formatting of all changed Python files, mypy over 209 source files, distribution version and lock checks, work index validation and both guides passed.
- Windows, Python 3.11.15, shared project environment and local native modules. The ten existing warnings cover the SQLite WAL version and an empty particle selection. No hosted workflows were requested.

快速测试通过 3,484 项，按标记排除 36 项。全量测试通过全部 3,520 项，无跳过。
Ruff、变更文件格式、209 个源文件的类型检查、发行版本、依赖锁、文档索引及双语示例均通过。
本地使用 Windows、Python 3.11.15 和已有原生模块。10 条已有警告涉及 SQLite WAL 版本
及空粒子选区。未触发远程工作流。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #80](https://github.com/wx-ys/pynbody-extras/pull/80) merged on 2026-12-20 at [`531b73d`](https://github.com/wx-ys/pynbody-extras/commit/531b73d951e4715686049bf9e12921c8e4dc5265).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
