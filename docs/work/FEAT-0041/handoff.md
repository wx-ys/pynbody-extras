## 2026-12-20 — Local verification / 本地验证

### Implementation and regression evidence / 实现及回归证据

- The first tests could not import the new measurements. A species selector initially failed in a field-name consumer. Eight existing measurements now accept matching selectors and retain field names. Direct number densities and explicit conversions agree across the tested pipeline.
- SPH interpolation initially hid a negative temperature, and a dynamic box was evaluated twice. Input validation now precedes SPH interpolation, and catalogues reuse the grouping box and existing binding results. Tests cover sparse frames, exact IDs, phase boundaries and exposure.
- A mutable gradient mapping broke replay. A scalar grid sampled on exactly three faces could pass as a vector, and interpolation could conceal negative density. The mapping is recorded at initialization, grid shapes are checked before constant broadcasting, and transport checks grid inputs. Weak gravity can mask relative error while preserving the force residual.
- Six files add 90 cases, covering gas species (20), ambient histories (21), Jeans analysis (17), catalogues (16), gradients and local dynamics (6), and surface transport (10). A focused run including the existing layer, replay, turbulence and surface contracts passed 136 tests.

首轮测试因测量入口缺失而失败。随后复现并修复了组分选择器接入失败、SPH 插值掩盖负温度、动态盒长重复计算、梯度配置回放不一致、三面片采样误收标量场和负密度被插值掩盖等问题。团块目录复用分组和束缚能结果。弱引力时可屏蔽相对误差并保留绝对残差。六个文件新增 90 项回归，含原有契约的定向测试通过 136 项。

### Numerical checks and limits / 数值校验与限制

- The Gadget3 snapshot 103 check used 3,403 stars and 4,410 gas particles in halo 0. Batched temperature, density, velocity and coverage agreed with three independent SPH calls. Reconstructing the hydrogen mass fraction gave a maximum absolute difference below 6 × 10⁻⁸. With prescribed isothermal test inputs, the four clump masses matched the grouped masses and vorticity agreed with Turbulence at all 4,410 positions.
- Thermal and turbulent Jeans quantities matched the corresponding Pynbody Tipsy formulas with aligned conventions. Time evolution was checked on synthetic frames. Periodic centers assume compact groups. Binding is an isolated particle calculation. Surface rates omit stress torques and moving-boundary work.

真实快照 103 的 0 号晕中有 3,403 颗恒星和 4,410 个气体粒子。批量温度、密度、速度及覆盖量均与三次独立 SPH 采样一致。还原氢质量分数的最大绝对误差小于 6 × 10⁻⁸。显式给定等温测试输入时，四个团块的质量与原分组一致，全部气体位置的涡量与原测量一致。热和湍流 Jeans 量与相同约定下的 Pynbody Tipsy 公式一致。时间演化用合成帧验证。周期质心假设团块紧致，束缚能仅用于孤立粒子组。曲面输运不含应力力矩和运动边界做功。

### Local commands / 本地命令

- Windows, Python 3.11.15, shared project environment, native modules and local data.
- `python -m pytest -q -m "not data and not slow"` passed 3,572 tests with 38 deselected in 217.71 s.
- `python -m pytest -q -rs --tb=short --durations=10 -p no:cacheprovider` passed all 3,610 tests with no skips in 254.15 s. The ten existing warnings concern SQLite WAL and an empty particle selection.
- Ruff lint, changed-file formatting, mypy on 214 source files, version and lock checks, work index validation and seven executable blocks per language passed. No hosted workflow was requested.

Windows 本地沿用项目环境和原生模块，快速测试通过 3,572 项，按标记排除 38 项。全量测试通过 3,610 项，无跳过。10 条已有警告涉及 SQLite WAL 和空粒子选区。Ruff、格式、214 个源文件的类型检查、发行版本、依赖锁、工作项索引及每种语言的七段示例均通过。未请求远程工作流。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #81](https://github.com/wx-ys/pynbody-extras/pull/81) merged on 2026-12-20 at [`32ee8de`](https://github.com/wx-ys/pynbody-extras/commit/32ee8de5064bc577e0cc48069189b619f07b2fb6).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
