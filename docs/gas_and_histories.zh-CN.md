# 从热气体分析到星系演化史

[English](gas_and_histories.md) · [气体输运与角动量](galaxy_diagnostics.zh-CN.md)

## 对照球壳剖面与投影信号

下面的两个粒子使用相同的能段发射系数，方便检验总光度是否等于体积发射量乘以该系数。
分析真实模拟时，可以用合适的等离子体模型为每个粒子分别提供发射系数。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import CGMProfile, GasProjection, RadialTransport, gas_projection_image

gas = pynbody.new(gas=2)
gas["pos"].units, gas["vel"].units, gas["mass"].units = "kpc", "km s^-1", "Msol"
gas["pos"][:] = [[2, 0, 0], [-6, 0, 1]]
gas["vel"][:] = [[10, 0, -20], [30, 0, 50]]
gas["mass"][:] = [2e5, 1e5]
gas["rho"] = SimArray([1e5, 4e4], "Msol kpc^-3")
gas["temp"] = SimArray([2e4, 3e6], "K")
gas["ne"] = SimArray([1e-3, 4e-4], "cm^-3")
gas["nH"] = SimArray([8e-4, 3e-4], "cm^-3")
gas["tcool"] = SimArray([20, 1200], "Myr")
gas["band"] = SimArray([1e-23, 1e-23], "erg cm^3 s^-1")

shells = dict(radial_edges=[0, 5, 10], temperature_cuts=[1e5])
grid = Bin1D("x", edges=[-10, 0, 10]) @ Bin1D("y", edges=[-10, 10])
measure = Pipeline({
    "gas": CGMProfile(**shells, cooling_time_field="tcool"),
    "flow": RadialTransport(**shells),
    "sky": GasProjection(grid, xray_coefficient_field="band"),
})
data = measure.run(gas).value
profile, sky = data["gas"], data["sky"]
image = gas_projection_image(sky, "compton_y")
assert image.shape == (1, 2)
np.testing.assert_array_equal(profile["count"], [[1, 0], [0, 1]])
np.testing.assert_allclose(profile["cooling_time"][1, 1], 1.2)
np.testing.assert_allclose(
    np.asarray(sky["xray_luminosity"]).sum(),
    np.asarray(profile["emission_measure"]).sum() * 1e-23,
)
```

对于包含多个粒子族的快照，使用 `measure.run(sim.gas)` 或在整个管线上应用
`FamilyFilter("gas")`。先统一中心，处理周期边界，再选定速度参考系。
投影沿视线积分所选区域的整个深度。若只需一定孔径或深度，请先筛选粒子。

Pynbody 在转换单位时会使用快照中的尺度因子和哈勃参数。字段应已存入内存或可从文件读取。
如果快照中的电子丰度表示每个氢核对应的电子数，应先换算为电子**数密度**。
可以用 `electron_field`、`hydrogen_field` 和 `temperature_field` 选定相应的字段。

### 读取剖面

- 数组前两维分别为球壳和温度相。数值半径使用当前位置单位，也可直接指定 `"5 kpc"`。
  球壳包含内边界，排除外边界。温度恰好等于分界值时归入较热相。
  原点粒子计入气体总量，其径向速度未定义，因此不计入通量。
- 每个粒子的体积为 $V=m/\rho$。体积发射量 `emission_measure` 为
  $\sum n_e n_{\rm H}V$，单位为 cm⁻³。各相的质量、体积占比分别以壳内所选气体的总质量、
  总体积为分母。体积占比的分母不含壳内空隙。空格总量为零，未定义的均值或占比为 NaN。
- 温度和逐粒子计算的熵代理量 $k_B T n_e^{-2/3}$ 均按质量加权。
  熵代理量的单位为 keV cm²。只要该格内有正质量粒子的电子数密度为零，其平均熵代理量便未定义。
- 可直接提供冷却时间，或用 `cooling_rate_field` 指定带符号的单位质量能量损失率。
  后一种方式仅对正损失率的粒子计算 $u/\dot{u}_{\rm loss}$ 再按质量加权，
  输出单位为 Gyr。`cooling_mass_fraction` 给出参与平均的质量占比。
  比内能字段默认为 `u`。两种输入均省略时不输出冷却量。

### 读取投影图

每个粒子的全部体积归入中心所在的像素。边界沿用 `Bin1D` 的规则。
显式给定的边界数组使用当前位置单位。若要用其他长度单位指定范围，可传入
`vmin` 和 `vmax`。投影数组的顺序为 `(nx, ny)`，转换为图像后为
`(ny, nx)`，保留以 kpc 表示的像素边界。空像素信号为零。

| 物理量 | 计算方法，其中 $A$ 为像素物理面积 |
| --- | --- |
| `optical_depth` | 对 $d\tau=\sigma_T n_e V/A$ 求和 |
| `compton_y` | 对 $d\tau\,k_B T_e/(m_e c^2)$ 求和 |
| `ksz_delta_t_over_t` | 对 $-d\tau\,v_{\rm los}/c$ 求和。未用于成图的坐标轴正向表示远离观测者，交换成图两轴时符号保持不变。 |
| `xray_luminosity` | 对 $n_e n_{\rm H}\Lambda V$ 求和，单位为 erg/s。也可以用 `emissivity_field` 直接指定能段内单位体积的辐射功率，单位为 erg/s/cm³。 |
| `xray_surface_brightness` | 本征面亮度 $L/(4\pi A)$，单位为 erg/s/cm²/sr。 |

默认只计算 SZ 信号。仅需 X 射线时，传入 `sz=False` 和一个 X 射线字段。
这里采用光学薄、各向同性辐射和非相对论 SZ 近似，未计入空间平滑、吸收、
宇宙学表面亮度衰减或仪器响应。

## 约束喷出和再吸积的时间

```python
import numpy as np
import pynbody
from pynbodyext.properties import ParticleSample, particle_trajectories

sample = ParticleSample([7])

def frame(radius):
    gas = pynbody.new(gas=1)
    gas["iord"] = np.array([7])
    gas["pos"].units, gas["vel"].units = "kpc", "km s^-1"
    gas["pos"][0] = [radius, 0, 0]
    return sample(gas)

tracks = particle_trajectories({4: frame(8), 5: frame(12), 6: frame(14), 7: frame(9)})
cycle, = tracks.recycling_events(10, times_gyr={4: 1, 5: 2, 6: 4, 7: 5})
assert cycle.ejection == (4, 5) and cycle.return_interval == (6, 7)
assert cycle.duration_bounds_gyr == (2, 4)
```

粒子在快照 4 和 5 之间穿出球面，在快照 6 和 7 之间返回。假定发生状态变化的每个区间只穿越一次，
粒子在外停留的时间为 2 到 4 Gyr。也可以按快照传入半径。恰好在边界上的粒子归到球外。
孔径随时间变化时，静止的示踪粒子也可能发生穿越。

同一模拟内应使用稳定且唯一的粒子或示踪粒子 ID，保持一致的定心和速度参考系约定。
仅按网格单元 ID 匹配无法确认在单元间交换的气体来自哪里。
选区要足够大，以便观测球外的粒子。缺帧或粒子从选区中消失会中断追踪，
默认只比较连续快照。未确认返回的事件会记录 `reason`，例如 `particle_missing`、
`snapshot_gap` 或 `not_returned`。

可用 `ParticleSample(ids, fields={"temp": "K"})` 采集其他标量。
若主分支表中已保存采样结果，可用 `particle_trajectories(table, "sample")` 离线读取。
轨迹按快照号升序、查询 ID 原有顺序排列，保留重复查询。用 `present` 标识每帧实际找到的粒子，
用 `reasons` 和 `refs` 查看每帧的缺测原因和结果回执。

若粒子宿主随时间变化，可使用 `ParticleSample(ids, key_fields=("ParentID",))`。逐帧关联宿主目录时，只读取 `tracks.present` 为真的 `tracks.keys["ParentID"]`。零也可能是有效标识。跨帧仍用相同的粒子或示踪 ID。

通过 `tracks.aperture_membership(radius_kpc)` 核对逐帧孔径、`inside` 和 `boundary` 掩码。首次落入和循环均把球面及无法数值分辨的样本视作球外。移动孔径可以产生几何循环，物质未必回落。解释时请记录定心、周期处理、孔径演化和实际时刻。详见[ADR-101](adr/0101-crossings-and-feedback.zh-CN.md)。

## 比较并合前后的标量测量

假设 `tree` 是已指定根节点且绑定了目录的 `StoredTree`，在数据库打开时执行下例。
关闭数据库后，仍可对重新载入的 `StudyTable` 和保留在内存中的相应并合树进行比较。

```python
from pynbodyext.properties import ParamSum, merger_changes, threshold_crossings

table = tree.study(calculations={"M": ParamSum("mass")}).run()
growth = threshold_crossings(table, "M", "1e10 Msol", direction="rising")
events = merger_changes(table, tree, "M", before=1, after=0, units="Msol")
for event in events:
    print(event.anchor, event.progenitors, event.delta, event.reason)
```

标量等于阈值时归入高值一侧。缺测或非有限值会中断阈值比较。
并合要求同一个后代具有多个直接前驱，该后代就是事件的锚点。
偏移量按主分支实际连边计数。默认比较第一前驱与共同后代，使用 `after=1`
可以沿后代方向再走一步。两种比较均可用 `max_snapshot_gap` 限制相邻记录的快照号间隔。

并合窗口中任一节点缺测，仍会保留事件并给出原因，变化量留空。
有完整数据时，`delta` 为后值减前值，`fractional_change` 为变化量除以前值，前值为零时留空。
两端结果的回执为 `before_ref` 和 `after_ref`。
可选的 `masses` 以（快照号，SubfindID）为键，值用太阳质量或可换算的物理量。
只有在同一快照上同时得到伴星系与第一前驱的质量时才报告直接质量比，用较小值除以较大值，
不推断历史峰值。对已存储的树会核对数据库、项目、树名和版本。
直接传入 `SubLinkTree` 时只能核对主分支坐标，需另行确认来源。
