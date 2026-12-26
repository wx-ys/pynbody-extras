## 2026-12-20 · Scope and initial tests

The first test collections failed with missing property modules and missing public exports. Existing scientific layers now handle the measurements. The binding calculations share a private potential evaluation helper. Total self-energy keeps its factor of one half. Unbinding uses the full specific potential. No new dependency, persistence schema or runtime changes.

最初收集测试时缺少物理量模块和公共导出。新增功能沿用现有科学计算层。两种束缚测量共用内部比势计算，系统自势能保留二分之一因子，逐粒子解绑使用完整比势。没有新增依赖，也没有修改持久化结构和运行时。

## 2026-12-20 · Numerical checks on Windows with Python 3.11

[Worked examples](../../simulation_measurements.md) · [中文示例](../../simulation_measurements.zh-CN.md)

All 184 new cases passed. Regressions caught a rounded growth-curve threshold, lost transmission at optical depth 60, masked velocity grids, mismatched radial axes and stacks with incompatible physical definitions. The five examples ran independently in both languages.

- In Gadget3, FoF and subhalo memberships agreed for all 189,613 dark-matter particles. Shared ID intersections were checked against subhaloes of the first 16 haloes. The first halo supplied 4,410 gas particles for independent wind and gravity checks and 3,403 stars for growth curves using mass as a light proxy. Constant emissivity tested integration only.
- Clipping 1,260 random rectangles against a unit disk differed from independent quadrature by at most 4.45×10⁻¹⁶ in area. A 91-direction spherical jump yielded a unanimous 2 kpc boundary. The jump is a candidate, without a physical shock classification.
- An extra scalar check with seed 19341 measured 50 systems containing 1,775 particles. All growth radii and removal passes agreed. The maximum absolute specific-energy difference divided by the largest absolute reference energy per system was below 9.3×10⁻¹⁶. The cases took up to nine passes. On 25 anisotropic velocity grids the maximum relative Parseval discrepancy was below 5.6×10⁻¹⁶.
- SI calculations independently verified Eddington rates and powers. The absorption checks included nonuniform channels, weak and saturated transmission, continuum padding, integrated line strength and direct numerical convolution of a Gaussian with a Lorentz profile. The tracer join uses explicit frame data only. No stellar population model, black-hole event history or ionization table was inferred.

184 项新增测试全部通过。回归测试发现并修复了累计光度阈值舍入、光深为 60 时透射率丢失、掩码速度网格未拒绝、径向轴错位及不同物理定义混叠。五组示例分别在中英文版本独立运行。

- Gadget3 中 189,613 个暗物质粒子的 FoF 与子晕归属逐行一致。共享编号的交集与前 16 个晕的子晕成员核对。首晕的 4,410 个气体粒子用于独立核对风和引力，3,403 颗恒星用质量代理光度检查累计半径。常数发射率只检验积分。
- 1,260 个随机矩形与单位圆的相交面积相对独立数值积分的最大绝对差小于 4.45×10⁻¹⁶。球对称跳变在 91 个方向上均得到 2 kpc 候选边界，未做物理激波分类。
- 随机种子 19341 的额外标量核验涵盖 50 个系统、1,775 个粒子，所有光度半径和解绑轮次一致。各系统最大比能绝对差除以该系统最大绝对参考比能，最大值小于 9.3×10⁻¹⁶。样例最多迭代九轮。25 个各向异性速度网格的 Parseval 等式最大相对偏差小于 5.6×10⁻¹⁶。
- 用国际单位制独立计算爱丁顿率与功率。吸收线核对了不等宽通道、弱吸收和饱和透射、连续谱填充、积分线强与高斯和洛伦兹轮廓的直接数值卷积。示踪粒子只在明确给定的帧中关联。没有推断恒星族模型、黑洞事件历史或电离表。

## 2026-12-20 · Local regression results / 本地回归结果

Version synchronization, lockfile, Ruff, formatting, mypy (203 source files) and documentation checks passed. The Windows fast suite passed 3,357 tests with 34 deselected. The first full run hit WinError 5 while an archive test replaced a temporary index. The 20 work-item tests passed in isolation. The complete rerun passed 3,391 in 269.84 s without skipping or modifying any test. The existing SQLite WAL version and empty-selection warnings remain.

版本、依赖锁、Ruff、格式、mypy（203 个源文件）和文档检查通过。Windows 快速套件通过 3,357 项，排除 34 项。首次全量测试的一项归档用例替换临时索引时遇到 WinError 5，单独复测工作项文件的 20 项均通过。全量重跑 3,391 项全部通过，用时 269.84 秒，没有修改或跳过任何测试。保留已有 SQLite WAL 版本及空选区警告。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #79](https://github.com/wx-ys/pynbody-extras/pull/79) merged on 2026-12-20 at [`413a3ca`](https://github.com/wx-ys/pynbody-extras/commit/413a3ca040a7fc4cd106d452d4398227509abfc1).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
