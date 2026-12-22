# 光学薄气体的 X 射线地图

[English](xray_maps.md) · [相机指南](../pynbodyext/viz/README.zh-CN.md) · [AREPO 示例](../examples/viz_xray.py)

单独获取 [yt APEC v3 发射率表](https://yt-project.org/data/apec_emissivity_v3.h5)并记录校验值。读取本地表需要 h5py。程序不会自动下载数据。下例将表放在工作目录，用两个单元演示。距离是为近邻模拟观测假设的值。

```python
import numpy as np

from pynbodyext import viz
from pynbodyext.properties import apec_band_table

table = apec_band_table(
    "apec_emissivity_v3.h5",
    bands={"soft": (0.5, 2.0), "hard": (2.0, 8.0)},
    redshift=0.0,
)
camera = viz.Camera((0, 0, 0), (0, 0, 1), 10, 10, 96)
maps = viz.xray_maps(
    camera, [[-2, 0, 0], [2, 0, 0]], table,
    temperature=[1.5e6, 4e6],
    hydrogen_density=[0.002, 0.001],
    electron_density=[0.0024, 0.0012],
    metallicity=[0.4, 0.2],
    include=[True, True],
)
counts = maps.expected_counts("soft", distance="10 Mpc", area="1000 cm^2", exposure="1e5 s")
assert np.all(np.isfinite(counts.data))
comparison = viz.panels(maps.energy, camera=camera, shared=True, style={"norm": "log"})
ratio = maps.hardness(photon=True)
```

## 物理模型

- `apec_band_table` 把观测能带上下限乘以 1 + z，在源静止系积分。使用 [yt APEC 表](https://yt-project.org/doc/analyzing/domain_analysis/XrayEmissionFields.html)，假定光学薄、处于碰撞电离平衡。原初组分和单位太阳丰度的金属组分分别积分。光子能量取通道中点。正系数在对数温度上按对数插值，端点含零时使用系数线性插值。保留压缩后的表可重放。旧的 `xray_band_table` 沿用原插值及倒能量积分。
- `xray_emissivity` 将组合后的系数乘以 nₑ nH。输入为 K、以 cm⁻³ 计的电子与氢核数密度以及太阳单位的金属丰度。含金属的表必须指定丰度。输出为单位体积的能量和光子发射率。已有的 `XRayBands` 也可使用压缩表计算粒子光度及本征分箱地图。
- `viz.xray_maps` 沿 Voronoi 单元的物理光程积分，除以 4π。能量再除以 (1 + z)⁴，光子数除以 (1 + z)³。所有气体共用表中的红移。输出 `energy` 和 `photon` 字典中的 ImageData 分别给出每秒、每 cm²、每 sr 的能量（erg）或光子数。乘以 (π/10800)² 可换算到每平方角分。`temperature` 按该能带能量发射率加权，单位为 K。无发射时温度和硬度比未定义。硬度比默认为能量的 (H − S)/(H + S)。
- 保留所有能影响视野的生成点。布尔掩码 `include` 可以关闭指定单元的辐射，并保留原网格。默认拒绝表外温度。`bounds="zero"` 让这些单元零发射，按生成点顺序在 `valid` 中标记排除项。非物理输入仍会报错。每批射线在各能带之间共享几何。
- 光子面亮度乘曝光时间、恒定有效面积和像素立体角给出期望计数。正交相机使用小角近似下的物理像素面积除以角直径距离平方。径向相机使用自身立体角。未包含前景吸收、致密天体辐射、点扩散函数、背景、能量重分布或计数噪声。

## 用快照运行示例

需指定绝对物理中心和观察方向。示例假设单原子理想气体及 0.76 的氢质量分数，采用 [TNG 字段约定](https://www.tng-project.org/data/docs/specifications/)。电子丰度同时参与平均分子量和电子数密度的计算，金属质量分数除以 0.0127。元素组成按统一比例缩放。恒星形成率为正的单元保留几何，不计辐射，其有效温度可能混合了未分辨的多相气体。解释小尺度结构前应检查适用单元的数量和最亮单元的光度贡献。

三个面板各自显示从峰值向下三个数量级的范围。比较能带强弱时应读绝对色标。需要共同的对数上下限时使用上面的共享色标示例。
