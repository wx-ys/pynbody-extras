# 守恒重建单元质量，渲染经尘埃消光的恒星族

[English](conservative_starlight.md) · [梯度与时间序列](evolving_volumes.zh-CN.md) · [示例](../examples/render_stellar_dust.py) · [数值验证](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0053/handoff.md)

## 重建单元平均值

```python
from pathlib import Path
import numpy as np
import pynbody
from pynbodyext.imaging.volume import VoronoiVolume

path = Path("testdata/arepo/agora_100.hdf5")
sim = pynbody.load(str(path))
sim.physical_units()
gas = sim.gas
base = VoronoiVolume.from_gas(gas, "rho", boxsize=sim.properties["boxsize"])
linear = base.with_gradients(
    "rho", neighbors=12, conservative=True,
    cell_integrals={"rho": gas["mass"]},
)
geometry = linear.cell_geometry()
m = linear["rho"].in_units("Msol kpc^-3") * geometry.volumes
np.testing.assert_allclose(m.in_units("Msol"), gas["mass"].in_units("Msol"), rtol=1e-12)
```

请使用构成网格的全部生成点。周期域在构造体数据时传入物理盒长或三个方向的长度。
非周期域省略 `boxsize`，向 `with_gradients` 传入 `bounds=[low_xyz, high_xyz]`。
两个角点的无单位数值按物理 kpc 解释。所有生成点和射线端点必须位于给定边界内。
相机裁剪范围通常不适合作为网格边界。

- `base.cell_geometry(indices=[0, 7, 9])` 在完整网格内测量指定单元。有限域还需提供
  `bounds`。原生索引用生成点之间的垂直平分面裁剪多面体。SciPy 回退路径检查每个顶点
  的最近生成点并加入缺失的平分面。大快照建议[重新编译原生扩展](../cpp/README.zh-CN.md)。
- `conservative=True` 把场值解释为单元平均值。返回的体数据会保存计算得到的体积、体积质心
  和包围半径。周期质心按基本盒中对应生成点所在的映像展开。
- 可选的 `cell_integrals` 将指定积分除以实测体积作为单元平均值。坐标写出时存在舍入误差时，
  这一点尤其重要。密度场可传入气体质量。无单位积分按场单位乘 kpc³ 解释。需要金属质量守恒时，
  应以金属质量为积分重建金属密度，分别重建两个因子无法保证其乘积的积分守恒。
- 可将位置参数中的场名换成 `gradients={"rho": grad}` 传入外部导数。守恒模式下不要设置
  `reference_points`。默认限幅同时作用于外部导数与拟合斜率。设置 `limit=False`
  仍能保留积分，但可能产生负密度。

设单元体积为 V，体积质心为 c，线性场及其积分满足

```text
q(x) = q_mean + gradient · (x − c)
∫cell q(x) dV = V q_mean + gradient · ∫cell (x − c) dV = V q_mean
```

限幅器为每个单元统一缩放一次梯度，要求其模长乘以质心到最远顶点的距离，
不超过中心值到局部极大值、极小值两者中较小的裕量。这样会抹平极值，保留非负性，
避免逐点裁剪。省略 `conservative` 仍使用原有生成点拟合。上面的断言核对平均值的归一化，
[数据测试](../tests/test_volume_stellar_data.py)另行在四面体上积分重建场。

探测器只采样有限条射线，视野边缘可能切开单元。因此柱密度总和会随重建方法、相机和分辨率变化。
程序不对结果图整体缩放以校正总质量。请比较单元积分，并逐步提高投影分辨率复测。

## 合成本征星光

`population_rgb(age, metallicity, initial_mass)` 使用当前 pynbody 简单恒星族表，
插值得到单位初始质量的三个 AB 波段绝对星等。返回形状为 (N, 3)、单位为 erg/s/Hz 的
SimArray，归一化采用表格在 10 pc 处的零点。请传入以年计的星龄、绝对金属质量分数和
以太阳质量计的初始质量，或单位可转换的数组。需要先把形成时间或尺度因子换算成星龄。

`StellarLayer.from_population(sim.s, reference="1e24 erg s^-1 Hz^-1")`
默认读取 `age`、`metals`、`massform`。也可通过 `age=`、`metallicity=` 和
`initial_mass=` 传入其他字段名或同序数组。初始质量缺失时不会自动代入当前质量。
三个通道共用同一归一化参考值。两个接口都支持 `bands=("i", "r", "g")`、
可选的 pynbody `table=` 和拒绝越界的 `bounds="raise"`。默认 `bounds="clip"`
会警告并报告越界数量，取相应表格边界的值。结果为静止系光度，未施加红移、
距离或探测器标定。

pynbody 2.8.0 所带的 LSST 表使用 CMD 3.7 和 Kroupa 初始质量函数。星龄范围为
3.981 Myr 至 12.59 Gyr，Z 范围为 0.00016 至 0.00947。AGORA 全部恒星的 Z 高于此上界，
本地 A1 示例全部恒星的 Z 低于此下界。这两组颜色用于演示。定量分析颜色时应提供覆盖目标
星族的表，并用 `bounds="raise"` 检查。cosmobox 测试使用了 28 颗落在表格范围内的恒星。

## 计算直接星光的消光

```python
from pathlib import Path
from examples.evolve_volume import fixed_camera
from examples.render_stellar_dust import load_population_scene, KAPPA
from pynbodyext.imaging.volume import TransferFunction

path = Path("testdata/arepo/agora_100.hdf5")
scene, masses = load_population_scene(path)
camera = fixed_camera(path, width=128)
tf = TransferFunction().dust(
    "rho", metallicity_field="metals", dust_to_metals=0.30, kappa=KAPPA
)
frame = scene.render(camera, tf, batch_size=512)
frame.draw(white=100, softening=0.8)
```

每个点源在各波段的衰减因子为 exp(−τ)，其中 τ 是从相机近平面到恒星位置沿视线对
κ 乘尘埃质量密度的积分。每条探测器射线都计入恒星所在单元的前景部分。重建场按有序
子段计算衰减。可以用 `scene.gas.render(camera, tf, stars=scene.stars, samples_per_cell=8)`
复测收敛性。气体发射、标量灰色透射率和覆盖率的含义不变。尘埃只作用于星光，
不加入散射回视线的光，也未计算尘埃热发射。

已有尘埃质量密度时，可使用 `tf.dust("dust_density", kappa=...)`。从气体密度估算时，
需同时指定金属质量分数和尘埃与金属的质量比。示例将比值统一取为 0.30，单元内金属质量分数
保持常数。缺失尘埃样本按透明处理。消光系数需按恒星通道顺序给出三个单位尘埃质量的消光截面。
更换波段时要同步更换 κ。

示例采用 [Draine 银河系 R_V=3.1 模型表](https://www.astro.princeton.edu/~draine/dust/extcurvs/kext_albedo_WD_MW_3.1_60_D03.all)。
在 pynbody 给出的 i、r、g 近似中心波长（8059.88、6594.72、4858.82 Å）处线性插值
C_ext/H，再除以每个氢核对应的尘埃质量 1.398 × 10⁻²⁶ g。所得消光系数约为 20,143、
27,061、40,272 cm²/g。每个波段只取一个代表波长，计入散射出视线的贡献。
恒星族表的金属丰度截断不影响这组系数。

## 复现图像

```sh
uv run --no-sync python examples/render_stellar_dust.py testdata/arepo/agora_100.hdf5 --width 512 --output agora-ssp
```

示例适用于 h=1、周期网格、非共动、单文件的完整 EMP 或 GFM 快照。
程序检查粒子顺序，并用文件内的代码单位换算星龄和初始质量。迁移至其他模拟时应核对
边界条件、字段定义和时间约定。

新目录中包含 `starlight.npz` 和 `comparison.png`。前者保存显示滤波前每个像素的
i、r、g 线性光度。两幅星光图共用高斯点扩散函数和显示拉伸。第三幅图给出平滑后
g 波段的 −2.5 log₁₀(直接光 / 本征光)。本征光太弱的像素被遮罩，色标在 3 等饱和。
图中百分比来自原始图像总和。用 `--dust-to-metals 0` 可验证零消光情形。
