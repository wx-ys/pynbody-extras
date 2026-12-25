# 选择实现测量的方法

[English](actions.md) · [智能体指南](README.zh-CN.md) · [恒星棒测量定义](bars.zh-CN.md)

先执行 `from pynbodyext import disclose`。通过 `disclose(kind="calculator", query="Fourier")`
检索已安装的测量。用 `disclose("docs/agent/actions.md", section="compose Combine existing measurements")["content"]`
单独读取下文的组合示例。安装包返回英文原文，标题前的简写用于定位本文段落。
根据科学问题选择一种方法。缺少数据或定义不清时先澄清条件。

各示例假定已准备好快照 `sim`。在源码仓库中可用 `from examples.stellar_bars import synthetic_disc`
和 `sim = synthetic_disc()` 创建示例数据。

## measure 直接使用已有专用测量

选择与目标物理量、输入和单位相符的公开测量。测量棒长时，先将快照 `sim` 中的恒星盘居中、对齐到 xy 平面，
确保位置和质量数值有限、带有物理单位且质量非负。按星系尺度设置柱半径分箱。
下面四个圆环适用于合成盘。

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
bar = rings.profile.bar()(sim.star)
length = bar.length.in_units("kpc") if bar.detected else None
```

合成盘上最外侧合格环的外缘为 3.5 kpc。未检出时棒长无定义。若已有一维 `rxy` 归档网格，
检查 `A2` 和 `angle2` 两列后用 `grid.profile.bar()`。测形态无需速度。
若用户要测转速，先区分峰值环、Dehnen 窗口和整个样本的惯量主轴。
一种方法足以回答时即可停止。需要多项关联输出时再查 `compose`。

## compose 组合已有测量

一项测量可作为另一项的输入，或多个输出共用选区时，可用 `Pipeline`。若要同时保留谐波剖面
和峰值环转速，先将 `sim` 中的恒星盘居中、对齐到 xy 平面并扣除整体速度。
`pos`、`vel` 和 `mass` 需数值有限、能分别转成 kpc、km/s 和 Msol，且质量非负。
示例的分箱范围为 0.5 至 4.5 kpc。

```python
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import BarStructure, FourierModes

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
modes = FourierModes(rings, modes=(2,), pattern_speed=True)
job = Pipeline({"modes": modes, "bar": BarStructure(source=modes)})
result = job.run(sim.star)
```

两个输出共用同一个 `modes` 节点。将共用的参考系变换绑定到 `Pipeline`。
检查 `result.value["bar"]["detected"]` 为真且 `pattern_speed` 有限后再报告转速，合成盘上为
30 km/s/kpc。若已有 `FourierModes` 结果字典，可直接调用 `bar_structure(data)`。
Dehnen 测量需要粒子。现有输出够用时即可停止。可由测量结果推导新量时再查 `derive`。

## derive 增加派生字段或后处理器

需要与网格对齐的新列时用 `@derived`，声明依赖、几何条件和版本。
若要从已有列计算标量，可用 `PostprocessorBase`，以一个计算器作为 `source`。
下面假定 `sim` 中的恒星盘已居中并对齐到 xy 平面，位置和质量数值有限，能分别转成 kpc 和 Msol，且质量非负。
计算通过判据的圆环内恒星质量占四个环内全部恒星质量的比例。

```python
import numpy as np
from pynbodyext.calculate import Bin1D, PostprocessorBase

@PostprocessorBase.dataclass
class CoherentRingMassFraction(PostprocessorBase[float]):
    min_bins: int = 2

    def process(self, grid):
        bar = grid.profile.bar(min_bins=self.min_bins)
        mass = grid["mass.sum"].in_units("Msol")
        total = mass.sum()
        return float(mass[bar.mask].sum() / total) if bar.detected and total > 0 else np.nan

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
source = rings.select("A2", "angle2", "mass.sum")
job = CoherentRingMassFraction(source=source)
fraction = job(sim.star)
```

合成盘上的比例为 0.75。这个量计入合格环内的所有恒星，其中可能有不属于棒的恒星。
未检出或总质量为零时返回 NaN。`process` 只读取传入的值。`source` 接受计算器，
离线计算时可对含上述三列的 `rxy` 归档网格调用 `job.process(saved)`。
这些列够用时即可停止。若定义需要已有测量未保留的逐粒子信息，再查 `calculator`。

## calculator 构建新的粒子计算器

现有测量及其组合都没有保留必要的粒子信息时，使用 `PropertyBase`。
下面以二阶谐波为例，按每颗恒星的质量与其柱半径的乘积加权。圆环中点无法还原这些权重。
应将 `sim` 中的恒星盘居中并对齐到 xy 平面，输入字段需带单位。

```python
import numpy as np
from pynbodyext.calculate import PropertyBase

@PropertyBase.dataclass
class RadiusWeightedA2(PropertyBase[float]):
    def calculate(self, sim, params=None):
        x, y, _ = np.asarray(sim["pos"].in_units("kpc"), dtype=float).T
        mass = np.asarray(sim["mass"].in_units("Msol"), dtype=float)
        if not np.isfinite([x, y, mass]).all() or (mass < 0).any():
            raise ValueError("Require finite x, y and finite nonnegative masses")
        weights = mass * np.hypot(x, y)
        total = weights.sum()
        if total == 0:
            return np.nan
        wave = np.exp(-2j * np.arctan2(y, x))
        return float(abs(weights @ wave) / total)

amplitude = RadiusWeightedA2()(sim.star)
```

合成盘上得到的无量纲振幅为 0.215。轴上的恒星权重为零。
仅凭此统计量无法判定星系中是否有棒。需要复用时，将类放在可导入的模块中，
显式声明参数，并测试单位、空选区、旋转和回放。
Python 实现通过验证后即可停止。只有明确的性能目标需要进一步优化时才查 `native`。

## native 仅在测出性能瓶颈后考虑原生实现

先明确耗时或内存目标，再用有代表性的负载建立基准。以下示例测量现有棒检出方法，
在 `sim` 中使用相同的恒星选区和固定圆环，要求盘面已居中并对齐到 xy 平面，位置与质量带有物理单位、数值有限且质量非负。
代码记录预热后五次调用的秒数。小样本仅供检查计时流程。

```python
from timeit import repeat
from pynbodyext.calculate import Bin1D

stars = sim.star
job = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4).profile.bar()
reference = job(stars)
times = repeat(lambda: job(stars), number=1, repeat=5)
```

记录粒子数、软件版本、硬件、线程数、峰值内存和耗时中位数。加载和缓存命中的耗时与计算分开记录。
现有实现达到目标时即可停止。否则先定位耗时操作并测试批处理或向量化。
若需增加原生内核，保留 Python 参考实现，比对掩码、单位、NaN、阈值边界和数值容差，
再重新测量端到端性能。本仓库的 C++ 架构改动需记录决策并经人工评审。
