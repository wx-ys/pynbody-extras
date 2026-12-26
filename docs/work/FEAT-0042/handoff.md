## 2026-12-20 — Local verification / 本地验证

### Regression evidence / 回归证据

- Initial tests failed on missing measurements. Follow-up failures reproduced a foreground lens value that could not replay, a spurious magnetic reversal after rotation, and a named density grid read as mass per cell. Recipes now encode foreground sources explicitly, magnetic projections respect input precision and joint grid sampling uses matching field names.
- Further regressions cover 64-bit labels and companion IDs, occupied and empty bin distinctions, rejection of weighted cell means in conditional sums, and conversion of cosmological factors before saving detached results.
- Eight new test files cover observation (15), lensing (11), disc magnetism (8), streamlines (11), ray geometry and transfer (14), shocks (12), density-weighted spectra (10) and bin statistics (15). The focused run with earlier contracts passed 172 tests.

首轮测试因测量入口缺失而失败。随后复现并修复了前景源临界面密度无穷大导致的回放失败、磁场旋转舍入造成的虚假反转、多源采样误把单元质量读成密度、64 位整数精度损失和共动单位换算问题。条件统计区分空格与非空格缺测，拦截将加权均值当作总量的输入。八个文件共新增 96 项，含相关原有契约的定向测试通过 172 项。

### Numerical scope / 数值范围

- On snapshot 103, halo 0, convergence and enclosed mass recovered about 4.076 × 10¹¹ Msol over 15,682 particles. An independent Einstein–de Sitter check verified a positive distance from redshift 1 to 2. The included background model assumes flat matter plus a cosmological constant. Expected X-ray counts use fixed effective area per band.
- Additional local checks used 4,410 gas particles. Temperatures and kernel coverage at 21 SPH streamline points matched separate samples. A 10³ grid projected along its third axis agreed with direct summation and recovered about 4.2754 × 10¹⁰ Msol in the selected box. Peak IDs and mass fractions at or above one million K agreed with direct selection and histograms in six populated annuli.
- Independent complex Fourier transforms checked both density exponents and all three velocity references. Shock consistency assumes locally planar adiabatic ideal gas jumps. Rays sample pixel centers and solve transfer with constant properties per cell and no scattering.

快照 103 的 0 号晕含 15,682 个粒子，会聚图和剖面均恢复约 4.076 × 10¹¹ Msol 的质量。独立解析校验确认从红移 1 到 2 的角径距离为正。内置背景假定平直物质与宇宙学常数模型，X 射线计数假定单个能带内有效面积恒定。

另用 4,410 个气体粒子检查了 21 个流线采样点、10³ 网格投影和六个非空环带的密度峰 ID 与高温气体质量占比，均与直接计算一致。独立复数傅里叶变换覆盖两种密度指数和三种参考速度。激波一致性假定局地平面绝热理想气体跃变，投影使用像素中心射线，传递按单元常量处理且不含散射。

### Local checks / 本地检查

- Windows, Python 3.11.15, shared project environment and existing native modules.
- `python -m pytest -q -m "not data and not slow"` passed 3,667 tests with 39 deselected in 259.25 s.
- `python -m pytest -q -rs --tb=short --durations=10 -p no:cacheprovider` passed all 3,706 tests with no skips in 293.21 s. Ten existing warnings concerned SQLite WAL and an empty selection.
- Ruff, formatting on 19 changed Python files, mypy on 220 source files, distribution and lock checks, the work index and nine examples per language passed. No hosted workflow was requested.

Windows 本地快速测试通过 3,667 项，按标记排除 39 项。全量通过 3,706 项，无跳过，10 条已有警告涉及 SQLite WAL 和空选区。Ruff、19 个变更文件的格式、220 个源文件的类型检查、发行版本、依赖锁、工作项索引和双语示例均通过。未请求远程工作流。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #82](https://github.com/wx-ys/pynbody-extras/pull/82) merged on 2026-12-20 at [`6f21ef0`](https://github.com/wx-ys/pynbody-extras/commit/6f21ef0d4fa0e4262dd1b52d9d42d3ad987a2887).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
