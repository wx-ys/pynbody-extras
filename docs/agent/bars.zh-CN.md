# 单快照恒星棒分析

[English](bars.md) · [智能体指南](README.zh-CN.md) · [可运行示例](../../examples/stellar_bars.py)

<a id="choose"></a>

## 选择测量方法

如果用户只说“模式速度”，先确认要测哪种转速。即使用同一批恒星，不同方法也可能得到不同结果。
选定方法前要核对可用输入。

| 目标 | 最少需要的数据 | 入口 |
| --- | --- | --- |
| 棒强度、方位角和长度 | 恒星位置与质量，或已保存的形态剖面 | [连续圆环](#peak) |
| $A_2$ 最大处的模式速度 | 另需恒星速度或已保存的转速剖面 | [峰值环](#peak) |
| 离线调整检出阈值 | 保存的 `rxy` 分箱列或 `FourierModes` 字典 | [复用测量结果](#saved) |
| 加窗模式速度及抽样误差 | 逐颗恒星的位置、质量和速度 | [Dehnen 加窗测量](#dehnen) |
| 整个样本的惯量主轴转速 | 逐颗恒星的位置、质量和速度 | [平面惯量](#inertia) |

<a id="inputs"></a>

## 检查选区和参考系

选定一个星系，处理周期边界，移至星系中心并将盘面对齐到 xy 平面。测量转速时还要扣除整体速度。
所有分支都要使用相同的恒星选区和参考系。`sim.star` 选择当前视图中的恒星族。
如果该族包含风粒子，先按模拟的恒星成员定义筛选。将可逆的[坐标变换](../../pynbodyext/transforms/README.zh-CN.md)
绑定到测量本身或其 `Pipeline`，让各分支共用同一参考系。

检查 `pos` 和 `mass` 的值是否有限，单位是否能分别转成 kpc 和 Msol，并确保质量非负。
测量转速还需数值有限且能转成 km/s 的 `vel`。保留宇宙学单位换算所需的上下文。
使用圆环时，可以在读取粒子前检查实际分箱轴。

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
print(rings.queries.describe("A2")["particles"])             # ('pos', 'mass')
print(rings.queries.describe("pattern_speed2")["particles"])  # 还需要 'vel'
```

这里的 `available` 只检查几何条件。球半径 `r` 和别名为 `rxy` 的 `x` 轴都不符合要求。
还需单独核对快照中的字段和单位。

<a id="peak"></a>

## 测量连续圆环的形态和峰值环的模式速度

使用上面准备的恒星和 `rings`，可用 `rings.profile.bar()(sim.star)` 测形态。
有速度时调用 `peak = rings.profile.bar(pattern_speed=True)(sim.star)`，先检查
`peak.detected` 再读取 `peak.peak_pattern_speed`。需要完整谐波表并复用它来检出恒星棒时，
可以组合以下计算节点。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import BarStructure, FourierModes

modes = FourierModes(rings, modes=(2,), pattern_speed=True)
job = Pipeline({"modes": modes, "bar": BarStructure(source=modes)})
result = job.run(sim.star)
bar = result.value["bar"]
if bar["detected"]:
    print(bar["strength"], bar["length"], bar["pattern_speed"])
```

`FourierModes` 默认计算转速。缺少速度时设 `pattern_speed=False`，并跳过读取转速键。
轴外每颗正质量恒星按实际方位角参与计算。每个圆环上的二阶模满足

$$
C_2=\frac{\sum_j M_j e^{-2i\phi_j}}{\sum_j M_j},\quad
A_2=|C_2|,\quad \theta=-\arg(C_2)/2\pmod{\pi}.
$$

瞬时模式速度由固定成员和质量时方位角的变化率给出，从 +x 向 +y 旋转为正。
粒子数过少的环可能不可靠，可在 `FourierModes` 上指定 `min_particles`。

默认判据从最强的合格环向两侧搜索，要求至少两个连续的环满足 $A_2 \ge 0.2$，
且方位角相对峰值环的偏差按 180° 周期折算后不超过 10°。半径上的空隙会中断区间。
`length` 取最外侧合格环的外边缘，单位为 kpc。强度、方位角（rad）与转速（km/s/kpc）
均取自峰值环。若 `detected=False`，报告未满足的条件并保留 NaN。
螺旋臂或潮汐结构也可能通过判据，解释为物理上的棒之前应检查图像。

<a id="saved"></a>

## 在没有粒子时复用测量结果

- 对 `SavedBins`，检查 `saved.axes[0].prop` 和 `saved.keys()`。一维 `rxy` 网格含
  `A2`、`angle2` 时可用 `saved.profile.bar()`。转速还需要 `pattern_speed2`。
  可在所需参考系生效期间用 `rings.select("A2", "angle2", "pattern_speed2")(sim.star)` 保留三列。
- 对 `grid.profile.select("A2", "angle2")` 返回的独立 `ProfileData`，使用
  `pynbodyext.calculate.PeakBar().apply(profile)`。需要转速时还要保存 `pattern_speed2`，
  并设置 `pattern_speed=True`。检出后仍要核对转速是否有限。
- 对傅里叶结果字典，将 `result.value["modes"]` 作为 `data` 传给
  `pynbodyext.properties.bar_structure(data, min_bins=4)`。`modes` 中必须恰有一个 2，
  还需 `r_min`、`r_max`、`amplitude` 和 `angle`。谐波数组的维度为（环，模），
  `pattern_speed` 为可选项。
- 缺少速度信息时无法给出转速。形态输入齐全时可提供形态测量。
  修改粒子选区、参考系或径向窗后需要用粒子重新测量。保存数据时一并记录原始选区和设置。

<a id="dehnen"></a>

## 测量加窗转速和误差

```python
from pynbodyext.properties import DehnenBar

window = DehnenBar(diagnostics=True)(sim.star)
if window.detected:
    print(window.pattern_speed, window.pattern_speed_error)
else:
    print(window.reason)
```

自动搜索使用重叠窗口。若已有独立选定的径向窗，可以用 `DehnenBar(region=(0.5, 3.5, 2.0))`
指定内半径、外半径和中心半径，单位均为 kpc。左闭右开的区间用于选取按半径排序的粒子。
读取 `R0`、`Rm` 和 `R1` 核对实际窗口。固定窗测量成功只说明窗内的谐波可测，
不能据此宣称自动搜索检出了恒星棒。

最终估计对每颗恒星施加平滑窗权重，并计入径向通量。环平均值无法重建这项测量。
方位角和转速误差描述固定窗下的抽样误差，不包含选择窗口、定中心和确定盘面方向的不确定性。
任一标准误差为零时，相关系数无定义。未检出时报告 `reason` 并保留未定义的转速。

<a id="inertia"></a>

## 测量整个选区的惯量主轴转速

用 `from pynbodyext.extensions.properties.generic import PatternSpeed` 导入平面惯量估计器，
调用 `PatternSpeed()(sim.star).in_units("km s^-1 kpc^-1")`。它按半径平方加权，包含径向运动。
需预先选定测量孔径，本方法不进行棒检出。近圆对称的样本可能得到不稳定或无定义的转速。
开启转速计算时，`FourierModes` 还会返回逐环的 `inertia_pattern_speed`。

<a id="verify"></a>

## 校验合成恒星盘

```sh
uv run --no-sync python -X utf8 examples/stellar_bars.py
```

[示例](../../examples/stellar_bars.py)在四个圆环上放置 32 颗恒星，并排除一个气体粒子。
峰值环半径为 2 kpc，$A_2=0.40$，方位角为 30°，模式速度为 30 km/s/kpc。
前三个环满足判据，棒长为 3.5 kpc。将最少环数提高到四个后未检出。
样本太小，无法自动检出 Dehnen 窗口。指定窗口得到 $27.276 \pm 2.256$ km/s/kpc，
整个恒星样本的惯量主轴转速为 22.991 km/s/kpc。合成时特意让峰值环比其他环转得更快。
[测试](../../tests/test_stellar_bars_example.py)校验了加权转速、缺少速度与离线测量的情况。

[分箱查询](../../pynbodyext/calculate/bins/README.zh-CN.md) ·
[谐波](../../pynbodyext/extensions/properties/dynamics.py) ·
[窗口与协方差](../../pynbodyext/extensions/properties/bar_pattern_speed.py)
