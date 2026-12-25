# 七个独立的组合测量示例

[English](workflows.md) · [查询指南](disclosure.zh-CN.md) · [恒星棒分析](bars.zh-CN.md)

每个示例都从合成数据开始，可以单独运行。执行 `from pynbodyext import disclose` 后，
用 `disclose("docs/agent/workflows.md", section="gas")["content"]` 读取气体示例。
将 `gas` 替换为其他小节的标题即可切换。应用到真实数据时，重新核对选区、单位和参考系。

## dynamics

在同一物理坐标系内选取恒星，并将原点移到指定中心。`InertiaTensor` 计算经典惯性张量，`PrincipalAxes` 再取主轴，在本例中最大主惯性矩对应薄盘法向。特征向量的符号任意，若主惯性矩简并，简并子空间内的单个方向也不唯一。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.properties import InertiaTensor, PrincipalAxes

stars = pynbody.new(star=4)
stars["mass"] = SimArray([1., 1., 1., 1.], "Msol")
stars["pos"] = SimArray([[2., 0, 0], [-2., 0, 0], [0, 1., 0], [0, -1., 0]], "kpc")
principal = PrincipalAxes(source=InertiaTensor())
moments, axes = principal.run(stars).value
np.testing.assert_allclose(moments.in_units("Msol kpc^2"), [2, 8, 10])
assert np.isclose(abs(axes[2, 2]), 1) and np.isclose(np.linalg.det(axes), 1)
```

## gas

采用物理气体密度，设氢的质量分数为 0.7，并给出参与形成分子的氢核占全部氢核的比例。在 `Pipeline` 中让两个 `GasSpeciesField` 共用同一个 `GasSpecies`，按气体单元对齐氢核和氢分子的数密度。每个 H₂ 分子含两个氢核，输入的分子比例需由模拟或指定模型给出。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import GasSpecies, GasSpeciesField

gas = pynbody.new(gas=3)
gas["rho"] = SimArray([1e-24, 2e-24, 1e-24], "g cm^-3")
gas["molecular"] = SimArray([0., 0.5, 1.], "1")
species = GasSpecies(0.7, h2_fraction="molecular")
fields = Pipeline({k: GasSpeciesField(k, source=species) for k in ("nH", "nH2")})
out = fields(gas)
n_h = out["nH"].in_units("cm^-3")
n_h2 = out["nH2"].in_units("cm^-3")
np.testing.assert_allclose(2 * n_h2 / n_h, [0, 0.5, 1])
assert np.isclose(n_h2[1], n_h2[2])
```

## catalogues

假设星系目录在 100 个共动立方 Mpc 的体积内完备，恒星质量以太阳质量为单位。
按对数质量分箱，每箱抽取一个星系，再将抽中星系的线性质量和入样概率的倒数传给
`mass_function`。本例的抽样分层和质量函数分箱一致，因此加权后能恢复各箱原始总数，
但权重无法补回原目录中漏掉的星系。

```python
import numpy as np
from pynbodyext.properties import mass_function, stratified_sample

mass = np.array([1.2e8, 2e8, 4e8, 1.2e9, 3e9])
edges = [8, 9, 10]
draw = stratified_sample(np.log10(mass), edges, per_bin=1, seed=5)
sampled = mass_function(
    mass[draw.indices], edges, volume_mpc3=100, weights=draw.weights
)
full = mass_function(mass, edges, volume_mpc3=100)
assert sampled.counts.tolist() == [1, 1]
assert np.allclose(sampled.density, full.density)
assert np.allclose(sampled.density, [0.03, 0.02])
```

## histories

在各次输出中使用同一套以晕中心为原点的物理坐标，按稳定的粒子 ID 追踪一个气体粒子。
将逐帧采样结果组成轨迹，分别确定首次进入 10 kpc 和 5 kpc 球面的时间区间。
延迟上下界假设相邻采样之间没有遗漏的离开和再次进入。

```python
import numpy as np
import pynbody
from pynbodyext.properties import ParticleSample, first_infall, particle_trajectories

frames = {}
for snap, x in enumerate([11., 8., 6., 4.], start=1):
    gas = pynbody.new(gas=1).gas
    gas["iord"] = np.array([42])
    gas["pos"].units = "kpc"
    gas["pos"][0, 0] = x
    gas["vel"].units = "km s^-1"
    frames[snap] = ParticleSample([42])(gas)
track = particle_trajectories(frames)
times = {1: 1., 2: 1.2, 3: 1.5, 4: 2.}
event, = first_infall(track, 10, times_gyr=times, inner_fraction=0.5)
assert event.outer.snapshots == (1, 2) and event.inner.snapshots == (3, 4)
assert np.allclose(event.delay_bounds_gyr, [0.3, 1.0])
```

## projection

按天球平面上的 x、y 和静止系视向速度分箱。把同一个质量立方体交给 `position_velocity` 和 `ppv_spectrum`，检查对空间求和后得到的速度谱及总质量。这里没有采用辐射率权重，速度窗以外的粒子不计入结果。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import PPVCube, position_velocity, ppv_spectrum

gas = pynbody.new(gas=2)
gas["pos"] = SimArray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
gas["vel"] = SimArray([[0., 0., -10.], [0., 0., 10.]], "km s^-1")
gas["mass"] = SimArray([2., 3.], "Msol")
sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
cube = PPVCube(sky, [-20, 0, 20])(gas)
pv = position_velocity(cube)
spectrum = ppv_spectrum(cube)
assert pv.shape == (2, 2) and spectrum.shape == (2,)
np.testing.assert_allclose(pv, np.diag([2., 3.]))
np.testing.assert_allclose(spectrum, pv.sum(axis=0))
np.testing.assert_allclose(spectrum.sum(), gas["mass"].sum())
```

## fields

先按粒子数细分物理空间，再用相同的叶格几何重新沉积质量。检查两种质量统计是否一致，并在一个格内点和一个越界点读取密度。本例有粒子的叶格体积是 1 kpc³，越界值为 NaN，不能填成零密度。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.properties import LeafGrid, leaf_deposit, leaf_sample

gas = pynbody.new(gas=2)
gas["pos"] = SimArray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
gas["mass"] = SimArray([2., 3.], "Msol")
grid = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
deposited = leaf_deposit(grid, gas["pos"], gas["mass"])
np.testing.assert_allclose(deposited["values"].in_units("Msol"), grid["mass"])
sample = leaf_sample(grid, [[1.5, 0.5, 0.5], [3., 3., 3.]])
assert sample["index"][1] == -1
np.testing.assert_allclose(sample["values"], [3., np.nan])
```

## statistics

在长 4 kpc 的一维周期区间上划分宽度为 1 kpc 的均匀网格。分块累加粒子数，将完整网格传给
`power_spectrum`，再把各波数区间的方差贡献之和与网格计数的总体方差比较。
傅里叶变换仍需将完整网格放入内存，计数中也包含采样噪声。

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext.properties import chunked_profile, iter_particle_chunks, power_spectrum

data = {"x": SimArray([0.2, 1.1, 1.4, 1.7, 2.5, 3.1, 3.3, 3.6], "kpc")}
blocks = iter_particle_chunks(data, ["x"], chunk_size=3)
edges = SimArray(np.arange(5.), "kpc")
grid = chunked_profile(blocks, {"x": edges})
spectrum = power_spectrum(grid, field="count")
assert grid["count"].tolist() == [1, 3, 1, 3]
assert np.isclose(spectrum["variance"].sum(), np.var(grid["count"]))
assert np.isclose(spectrum["variance"].sum(), 1.)
```
