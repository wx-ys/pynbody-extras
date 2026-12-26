# FEAT-0044: 组合带类型的分箱测量与后处理器

[English](en.md) · [架构决策](../../adr/0033-bin-measurements-and-posts.md) · [使用指南](../../../pynbodyext/calculate/bins/README.zh-CN.md) · [验证记录](handoff.md)

## 目标

在现有计算器 DAG 上落实已批准的[第三版方案](../SPIKE-0006/zh-CN.md)。
用户只导入 `Bin1D` 就能查看实测值，把模拟输入移到最后即可构造可回放的计算器。

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
grid = rings(sim)
a2 = grid.star["A2"]
q = grid["toomre_q_star"]
peak = rings.profile.bar(pattern_speed=True)(sim.star)

x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
mass = (x @ y)["mass.sum"]
gini = mass.image.psf(fwhm=0.5).gini()
value = gini(sim.star)
```

样本已居中并处于盘面静止参考系。在网格上选粒子族沿用已有边界。
给配方传入粒子族会在该族上确定边界，等粒子数分箱时需区分两者。

## 验收标准

- [x] 配置好的 `Post` 支持 `op(source)(sim)` 与 `op.apply(value)`。
  绑定时复制静态参数，回放时校验操作和依赖版本。
- [x] `x @ y` 和 `x @ y @ z` 共用 BinND 执行器。字段类型限制
  `.profile` 和 `.image` 的可用维数，分别在启用和关闭 mypy 插件时验证。
- [x] `@statistic` 处理单箱归约。`@derived` 声明轴、依赖、粒子字段和版本。
  已有网格能访问新注册的名称，带参查询不可变，SPH 需显式支持。
- [x] 选列配方在坐标系恢复前计算所需列。独立字段、剖面、图像和记录归档后
  保留后处理需要的几何和单位。归档缺列会报错。
- [x] 共享的科学数值内核与已有计算器对照，独立加窗估计与 patternSpeed 0.6.3 对照。

## 迁移

| 原入口 | 新入口与含义 |
| --- | --- |
| `FourierModes` | `rxy` 上的 `A1` 至 `A6`、`phase2`、`angle2`、`pattern_speed2` 和 `queries.fourier(m=...)`。只测光度形态无需速度 |
| `RotationCurve` | `r` 或 `rxy` 上的 `v_circ`、`omega`、`kappa`、`kappa_squared`。球内质量计入首箱以内质量。保留旧 `vcirc` 和逐箱累计 `enclosed_mass` 的区别 |
| `VelocityAnisotropy` | `r` 上的 `beta` 与球坐标各分量速度弥散 |
| `ToomreQ` | `rxy` 上的 `toomre_q_star`、`toomre_q_gas` 和 `toomre_q_rw`。当前选区决定引力，旧入口仍支持外部曲线依赖 |
| `BarStructure` | `.profile.bar()` 准备 `A2`、`angle2`，开启 `pattern_speed=True` 后由最强环提供 `peak_pattern_speed` |
| `ImageClumps` 与图像处理 | `.image.clumps(...)` 共用分割内核。PSF、平滑、固定种子加噪、Gini 和 M20 复用现有图像操作 |

[双组分薄盘近似](https://arxiv.org/pdf/1101.4519#page=4)的两项均用 π，恒星 Q 乘 3.36/π 换算。
气体用声速的质量加权均方根。气体与双组分 Q 用受控样本及 AGORA 数据验证。
仅在 AGORA 测试中按理想气体 γ = 5/3 从内能构造 `cs`。
独立的 `DehnenBar` 在选区内重新对粒子加窗。[抽样误差](https://arxiv.org/pdf/2211.00674#page=7)
以窗口固定为条件，传入 `region` 会跳过自动识别。

## 范围

保留原有物理量构造器。重新选粒子、外部引力和专门投影算法继续提供粒子层入口。
线性拟合使用所有有限样本，等权处理。新模型和分类器可实现 `ProfilePost`。
已导入的插件支持运行时发现。显式插件类提供静态类型。暂未提供通用体数据后处理。

## 后续属性迁移

[迁移指南](../../../pynbodyext/calculate/bins/MIGRATION.zh-CN.md)逐一列出包级导出，提供角动量、
化学丰度和投影视向速度矩的可执行示例。输入定义相同的入口共用数值内核。
可用 `select(*keys)` 一次测量多个命名列或参数化列，共用坐标轴，并保留版本、单位和宇宙学换算因子。

- 径向查询涵盖自旋、丰度、恒星光度和颜色、Jeans 尺度、透镜、自由落体、气体相态与静力学支撑。
  自由落体、CGM 与平衡测量使用连续右开球壳。计算引力时包含选区内首个边界以内的质量。
- 二维图涵盖视向运动学、气体投影、柱密度和谱温度。恒星形成律同时支持环带和笛卡尔投影。
  标量沉积与极值取样按各自适用的几何条件选列。
- 可离线分析自旋方向、丰度梯度、PSF 与孔径运动学、覆盖率、条件分布、等亮度区和 PPV 折叠。
  X 射线波段和气体投影支持从已有产品提取带物理坐标的图像。
- 动态上游输入、重选粒子、额外坐标系和多对象产品保留原接口。静态检查覆盖维度专属操作、
  查询参数和结果类型。物理适用条件在运行时验证。

## 复审标准

- [x] 图像配方、插件视图和原属性适配器共用 `calculate.ImageClumps`。
  粒子加窗测量迁入 `bar_pattern_speed` 模块，保留 `DehnenBar`。
- [x] 参数化剖面选列可回放，公开类型可解析，绘图模块按需加载。
  图像物理阈值、核宽和拟合参数在离线状态下仍可换算。
- [x] 验证整型和浮点边界、近刚体的棒速误差、冷谱线、可变权重、插件版本及只读 SPH 变换输入，
  并记录[历史结果的重算条件](../../../pynbodyext/calculate/bins/MIGRATION.zh-CN.md)。

## 结果

带类型的分箱查询与数值后处理器一同实现，历史列的兼容性见[迁移指南](../../../pynbodyext/calculate/bins/MIGRATION.zh-CN.md)。

[PR #84](https://github.com/wx-ys/pynbody-extras/pull/84) 于 2026-12-20 合并（`0fd87a8`）。[验证记录](handoff.md)
