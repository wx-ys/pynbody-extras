## 2026-12-20 · Windows · Python 3.11.15

The maintainer approved [SPIKE-0006](../SPIKE-0006/en.md) and requested implementation
from the lowest layers up. [ADR-033](../../adr/0033-bin-measurements-and-posts.md)
records the decision. Local implementation is ready for review. No external publication.

维护者批准第三版方案并要求从底层开始实施。架构选择已记录在 ADR-033。
本地实现已可评审，未对外发布。

### Red to green / 失败与修复

- Missing `Bin2D`, `Post` and `DehnenBar` initially prevented collection.
  Added the public types, shared binding, projections, extension catalogue and particle estimator.
- Added regressions for mask orientation and mutation of static settings after binding,
  read-only plugin input, physical PSF widths, missing profile columns, operation versions,
  seeded noise, geometry-aware discovery and multi-column plugins.
- The external type fixtures exposed `Param` in the public constructor and a missing
  `PeakBarResult.method` annotation. Corrected those annotations and verified expected errors
  for invalid dimensions and operation order.
- 最初新入口尚未实现，测试在导入阶段失败。随后逐项验证配方回放、掩码方向、绑定参数隔离、
  只读输入、PSF 单位、缺列报错、版本、随机种子、按轴发现和多列插件。
  外部类型检查发现并修正了构造参数类型和峰值环结果的方法标识。

### Verification / 验证

Use the project virtual environment. GNU Make was unavailable on this Windows host.
The full pytest run includes data-backed, slow and packaging tests.
Build tests needed access to the existing uv cache.

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.\.venv\Scripts\ruff.exe check --no-fix pynbodyext
.\.venv\Scripts\python.exe -m mypy pynbodyext tests/typing/bin_fields.py
.\.venv\Scripts\python.exe -m mypy --config-file= --follow-imports=silent --ignore-missing-imports --warn-unused-ignores tests/typing/bin_fields.py
.\.venv\Scripts\python.exe -m pytest -q --tb=short
.\.venv\Scripts\python.exe scripts/check_docs.py
```

- The full run passed 3,867 tests. After adding the AGORA Q check, both complementary
  selections passed, with 3,824 fast tests and 44 data or slow tests (3,868 total).
  Ten warnings came from the SQLite WAL checks and an empty selection.
  Ruff and mypy passed. A clean installation of the Windows core wheel outside the source tree
  included `py.typed`. The consumer fixture passed there with the plugin on and off.
  The six [guide](../../../pynbodyext/calculate/bins/README.md) examples ran in order
  with 8,000 synthetic stars and 2,000 gas particles.
- 全量运行通过 3,867 项。补入 AGORA Q 对照后，分组重跑通过 3,824 项快速测试和 44 项数据或慢速测试，
  合计 3,868 项。10 条警告来自 SQLite WAL 与空选区。Ruff 和 mypy 通过。
  在仓库外安装 Windows core wheel，确认包含类型标记，开启和关闭插件均能验证外部用例。
  指南的六段示例已在含 8,000 颗恒星、2,000 个气体粒子的合成样本上顺序执行。

### Scientific comparisons / 科学核对

- [Radial tests](../../../tests/test_bin_radial_science.py) cover frame and unit
  conversion, member counts, Fourier orientation and speeds, enclosed mass,
  rotation curves, anisotropy and stability. The Gadget halo comparison checks stellar Q.
  The reference halo lacks the required gas sound speed. After the full run, an additional
  AGORA regression passed along with all 16 other radial tests. We supplied ideal-gas
  `cs² = (10/9)u` in the test only. With the same κ, recomputing gas and two-component Q
  from individual particles in 20 annuli agreed to within 1.2e−14 relative error.
- [Windowed bar tests](../../../tests/test_dehnen.py) include time reversal,
  flux and covariance, degeneracy and AGORA. A separate local check against
  [patternSpeed 0.6.3](https://github.com/WalterDehnen/patternSpeed/tree/b869f301ed93d2d0d09ca479dfb2603584e3ab75)
  found the same decisions in 48 variations, with 15 detections. The largest absolute
  difference on detections was 1.05e−14. Both methods of window selection in the
  100,000-particle example retained 81,702 particles. For 15,848 AGORA stars the
  automatic search gave no detection in either implementation. Six fixed-window
  comparisons differed by at most 5.69e−14. The reference ran with a process-local
  NumPy 2 compatibility adaptation. It is not a package dependency.
- 径向测试包括参考系、单位、成员、Fourier 方向与速度、内含质量、旋转曲线、速度各向异性和稳定性。
  Gadget 样本实测核对恒星 Q。全量回归后新增 AGORA 气体和双组分 Q 对照，径向测试 17 项全部通过。
  仅在测试中用 `cs² = (10/9)u` 指定声速，共用 κ 独立重算 20 个环，最大相对误差低于 1.2e−14。
  与本地 patternSpeed 0.6.3 对照 48 组设定，15 次检出，判定全部一致。
  AGORA 双方均未自动检出，六组固定窗测量最大绝对差 5.69e−14。
  误差限于给定窗口内的抽样，不含定心、盘面对齐和选窗误差。


## 2026-12-20 · Follow-up migration / 后续属性迁移

The maintainer requested the remaining compatible properties and a full inventory.
See the [migration guide](../../../pynbodyext/calculate/bins/MIGRATION.md) for the
66 re-exporting modules, all 217 package exports and the module-only `generic.PatternSpeed`.
Each entry identifies the reusable measurement, the value operation or the reason for
keeping a distinct contract. The three examples run consecutively on 8,000 synthetic
stars and 2,000 gas particles with O and H mass fractions. The six original examples
also passed.

按维护者要求继续迁移，并核对全部 66 个导出模块、217 个包级公开符号及模块内单独导出的
`generic.PatternSpeed`。迁移指南区分可复用测量、数值后处理与专门计算的适用条件。
原指南六段示例和新增三段示例均在含 8,000 颗恒星、2,000 个气体粒子的合成快照上执行通过。

### Red to green / 失败与修复

- Missing multi-column selection, measurement factories and post operations failed first.
  Added plan, live and archive tests, including omitted inputs and non-square images.
  These caught missing gas-only options and the need for an explicit lensing geometry.
  The full run caught a changed SPH pair iterator call and two transient import failures
  during the shell refactor. All 104 targeted cases passed after restoring the original
  sampler call contract and completing the imports.
- Lossy unit labels broke six checks on values and detached measurements. Two recipe tests
  exposed a collision between `1.23455 kpc` and `1.23457 kpc` around a particle at
  `1.23456 kpc`. Preserve exact scale factors in storage, images and signatures.
  Exact historical labels remain unchanged. Recompute from original inputs if an old
  file has already rounded the scale.
- 先复现缺失的选列、查询和后处理入口，再核对在线、离线、缺输入与非方图。测试发现气体独立测量
  与透镜几何输入需单独处理。首次全量还暴露 SPH 邻居对调用约定变化和球壳重构中途两处导入失败。
  恢复调用约定并完成模块迁移后，相关 104 项通过。
- 六个单位精度测试和两个配方边界碰撞测试先失败。修复存储、图像和签名中的单位尺度后，
  `1.23456 kpc` 的粒子能正确区分上述两个边界。已有精确标签不变，历史文件中丢失的精度需从原始输入重算。

### Scientific comparison / 科学对照

A local check loaded the Python sources of `1a80fad` from a Git archive in a separate
process, using the same native extension and runtime. The current process used typed
queries and posts. Seed 11238 generated four successive samples of 3,500 gas particles
with `a=0.625`, `h=0.72`, 25 spherical or cylindrical shells and 13 × 9 grids in
xy, zx, yz and yx order. The two weighting choices were mass and a supplied light field.
The projection used a 3 × 3 PSF, axis ratio 0.74, PA 32 degrees and apertures at 1, 2
and 4 kpc. Compared spin angles, retrograde fractions, specific angular momentum along z,
abundance ratios, logarithms and gradients, five projected maps and five aperture
measurements. All 3,008 scalar entries had matching NaN masks and zero maximum absolute
difference on finite entries. This comparison covers those settings. Separate tests
exercise Gadget and AGORA data, two-phase budgets, empty shells and signed velocities.

独立进程载入 `1a80fad` 的 Python 源码，原生扩展与环境一致。随机种子 11238，连续四组各
3,500 个气体粒子，25 个球壳或柱环，四种投影轴顺序，质量或光度权重，3 × 3 PSF 与三个椭圆孔径。
比较自旋角、逆行质量分数、z 向比角动量、丰度比、对数丰度、梯度、五张投影图和五项孔径量，
共 3,008 个数值。NaN 位置相同，有限值最大绝对差为零。该对照仅覆盖上述配置。
另用 Gadget、AGORA 和受控数据核对真实样本、多相预算、空壳和速度符号。

### Final verification / 最终验证

The full Windows Python 3.11 run passed 3,953 tests in 245.29 s. The 10 warnings
come from SQLite WAL checks and one empty `ParamSum` selection. Ruff, documentation,
version consistency, lock and diff checks passed. Mypy passed on 261 source files and
on the consumer fixture without project configuration. The fixture includes 43 type
assertions and 14 negative cases. No new dependency or external publication.

Windows Python 3.11 全量 3,953 项通过，耗时 245.29 秒。10 条警告来自 SQLite WAL
与一次 `ParamSum` 空选区。Ruff、文档、版本、锁文件和差异检查通过。mypy 通过 261 个源文件，
外部配置用例同样通过，覆盖 43 个类型断言及 14 个错误调用。未添加依赖或对外发布。


## 2026-12-20 · Review before PR / 提交前复审

### Red to green / 失败与修复

- [Interface checks](../../../tests/test_bin_review.py) initially failed 16 cases.
  The registered image operation now accepts a measured image or a plan through
  `calculate.ImageClumps`. The historical property selects the field and delegates.
  The image view loads on first use. Profile selections serialize versioned keys.
  Public type annotations resolve without eager plotting imports. Two further cases
  exposed an isophote threshold in the wrong units and detached fit parameters
  requiring the old snapshot. All 18 passed after separating pixel and coordinate
  conversions and retaining the original unit context.
- [Query identity](../../../tests/test_bin_query_identity.py) caught stale anonymous
  weights, ambiguous archive labels, untracked transform versions, incorrect
  fractional percentiles and mutation by an SPH callback. Check array weights by
  content and units, distinguish booleans from integers and protect shared inputs.
- [Scientific cases](../../../tests/test_bin_scientific_units.py) exposed custom
  weights with unresolved Hubble factors, cold-line dispersion errors, inconsistent
  shell membership and enclosed masses on float32 ties, a missing lensing core and
  time-window and annular cancellation. The stellar and gas properties share the
  corresponding kernels. [Radial tests](../../../tests/test_bin_radial_science.py)
  also cover integer overflows, zero-mass velocity outliers and annulus overlap.
- [Windowed bar tests](../../../tests/test_dehnen.py) use retained patternSpeed 0.6.3
  reference values, an analytical nearly rigid sample and an exactly rigid sample.
  The former recovered a standard error around 1.0242e-7 km/s/kpc previously lost
  to subtraction. The latter has zero rate error and undefined correlation.
  Keep the inertial diagnostics and the additional rotating moments. Handle a
  terminal singleton without constructing an invalid last window.

接口复审先复现 16 项失败，再补两项裸阈值与离线拟合的回归。修复后 18 项通过。
`calculate.ImageClumps` 负责图像后处理，旧属性保留字段选择。查询缓存区分匿名权重内容、
单位和插件版本。修复了冷谱线弥散、单精度壳边界、透镜中心质量、窄环面积、时间窗口、
整数溢出和零质量速度离群。加窗棒速在共同旋转的参考系中传播误差，保留原有惯性系矩。
近刚体样本恢复约 1.0242e-7 km/s/kpc 的非零误差。严格刚体误差为零，相关系数未定义。
本轮使用已固定的 patternSpeed 参考值，没有重新执行此前的 48 组外部比较。

### Verification / 验证

Windows Python 3.11.15 passed all 4,015 collected tests in 221.69 s, with nine SQLite
WAL warnings and one empty selection. The repeated 3,008-element comparison to `1a80fad`
matched the earlier results. All nine guide blocks and the PR example ran. Mypy
passed on 261 files and on a consumer fixture with 49 positive and 16 negative checks.
Ruff passed on the package and formatting passed on all 84 changed package Python
files. Documentation, distribution versions, lockfile and staged diff checks passed.
An offline core installation outside the checkout passed the native probe, the
new imports and consumer mypy without SQLAlchemy. Use `python -I -X utf8` on a GBK
host because isolated mode ignores `PYTHONUTF8`. No Linux or macOS run in this review.

Windows Python 3.11.15 全量 4,015 项通过，用时 221.69 秒，九条 SQLite WAL 警告和一次空选区警告。
重新以 `1a80fad` 对照 3,008 个数值，结果一致。九段文档和 PR 示例均运行通过。
两套 mypy、Ruff、文档、发行版本、锁文件和暂存差异检查通过。仓库外的独立 core 安装
在没有 SQLAlchemy 时通过原生探测、导入与类型检查。本轮未运行 Linux 或 macOS。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #84](https://github.com/wx-ys/pynbody-extras/pull/84) merged on 2026-12-20 at [`0fd87a8`](https://github.com/wx-ys/pynbody-extras/commit/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
