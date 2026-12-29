# 绘制恒星运动学成分

[English](stellar_maps.md) · [可运行示例](../examples/stellar_maps.py) · [测量定义](stellar_decomposition.zh-CN.md) · [设计](adr/0083-stellar-maps.zh-CN.md)

## 从已有结果开始

如果已有分解结果 `parts`（StellarComponents），一行即可对照轨道分布和各个成分。返回的 PanelGrid 能继续访问实测图像和配准相机。

```python
import numpy as np
from pynbodyext import properties as p, viz

grid = viz.stellar_overview(parts, soft=True, width="32 kpc")
grid.figure.savefig("stellar-overview.pdf")
edge_velocity = grid["edge.total.velocity"]
```

从星系视图 `sim` 开始时，先用合适的质量源、中心和静止系速度[测量一次特征](stellar_decomposition.zh-CN.md)。下文假定成分名称来自 GMM。只画总图时也可以直接传入 `f`。

```python
f = p.StellarKinematics(aperture="30 kpc")(sim)
parts = f.decompose(counter_cut=-0.5)
print(parts.names, parts.warnings)
```

### 如何读总览图

- 上排对比圆度、归一化能量和盘面内比角动量与圆轨道值之比构成的三个平面。三个坐标都有限的恒星才进入统计，每格质量共用同一色标。自动范围在边缘留出少量空白。下方总图仍含缺少轨道坐标的已测恒星。
- 叉号标出高斯中心，椭圆颜色对应下方成分列的色条。多个高斯可归入同一成分。边缘协方差椭圆默认取马氏半径 1.5，设置 `ellipses=None` 可隐藏。仅实际参与拟合的坐标对有椭圆。混合模型可用 `cuts=True` 在第一幅图中标出高斯中心的分组阈值。单颗恒星可跨过这些线。
- 下方依次是共享色标的正视和侧视面密度，以及带正负号的质量加权平均视向速度。侧视探测器行数减半并向上取整，物理像素尺度相同。速度图默认遮蔽有效粒子数小于 5 的像素，全图缺测时有文字提示。
- 第一列为总量。其他列标注该成分占**裁剪前全部已测恒星质量**的比例。默认显示质量为正的成分。可设置 `components=("bulge", "halo")` 只比较球核、恒星晕与总量，或设为 `"total"` 用紧凑布局查看总图。可通过 `colors` 字典改变标记及列标题色条。
- 正视总图的实线、虚线分别标出包围已测恒星质量 50% 和 90% 的最小投影半径，按未平滑的恒星位置计算。默认画幅宽为后者的 2.4 倍，半径为零或不可用时取 30 kpc。用 `radii=False` 隐藏圆圈。比较不同星系时可明确指定相同物理宽度。若极轴无法确定，请用 `stellar_maps` 明确指定视线。

## 每个视角使用一个探测器

以 `parts.names` 中的实际名称为准。比如 `circularity` 提供 `disk` 和 `counter_disk`，`zana` 区分 `thin_disk` 和 `thick_disk`，混合模型通常返回 `bulge`、`halo`、`warm_disk` 和 `cold_disk`。后两者由拟合中心定义。几何上的厚盘还需要独立证据。

```python
options = dict(width=36, resolution=320, sigma=1.2, soft=True, time=13,
               fields=("surface_density", "velocity", "dispersion"),
               components=("total", "cold_disk", "warm_disk"), min_effective=5)
face = viz.stellar_maps(parts, **options)
edge = viz.scene(parts).stellar_maps(view="edge-on", **options)
grid = viz.stellar_panels({"face": face, "edge": edge}, figsize=(11, 21))
density = face.image("cold_disk.surface_density")
print(density.units, density.shape)
```

- 默认是 30 kpc 见方、256 × 256 像素的正交投影。`view` 接受 `"face-on"`、`"edge-on"`、三维法向量或**已平移到星系中心的坐标系**中的[相机](../pynbodyext/viz/README.zh-CN.md)。传相机时，由相机指定中心、向上方向、深度和分辨率。自动相机的深度包含给定的完整样本。正视使用盘面基底的 x、y，侧视使用 x、z 且视向为 −y。速度沿法向为正。自定义视角使用 u、v 轴。
- 探测器各面下界包含、上界排除。每个点落入一个像素。ImageData 数组按 [y, x] 索引，`resolution` 按 (nx, ny) 给出。`sigma` 是选定视场及深度后在反射边界上施加的高斯宽度，单位为像素。画幅外粒子不参与平滑。
- `stellar_panels` 为每种物理量跨视角共享色标和范围。速度使用对称范围，有正值的可加量与面密度默认显示峰值以下四个数量级，空图使用平方根拉伸。可像 `viz.panels` 一样设置 `styles`、`scale_groups`、`axes`、`mosaic` 和 `fields`。不同探测器或估计也可交给 `viz.panels` 独立排版。即使元数据吻合，也无法证明两份外部输入完全相同。

### 解释前先核对质量收支

默认的 `total` 含全部已测恒星行，包括未束缚及其他未分类行。孔径会限制这个样本。需要扩大范围时，显式提供**同一时刻、同一坐标系**的原生 `sim` 视图。已测 ID 处的位置、速度和质量必须吻合。其余符合条件的恒星归入 `unmeasured`。硬分类按标签取值，低于阈值被拒分的行计入 `unclassified`。软分类保留所有模型提案，只有各类权重之和为零的行才计入 `unclassified`。

```python
obs = viz.stellar_maps(parts, sim=sim, fields="mass", width=36, soft=True, sigma=1)
budget = obs["mass_budget"]
for name, (all_mass, inside, outside) in budget.items():
    np.testing.assert_allclose(all_mass, inside + outside)
    np.testing.assert_allclose(obs.image(name + ".mass").data.sum(), float(inside))
keys = (*parts.names, "unclassified", "unmeasured")
np.testing.assert_allclose(budget["total"], sum(budget[k] for k in keys))
```

只选择部分成分时，预算也只包含对应条目。若未传 `sim`，请在上面的求和中省去 `unmeasured`。分解的成员概率仅在指定模型和选择下解释。

### 恒星族字段与分辨率

使用同一波段的线性光度，金属丰度用非负线性值。接口不做恒星族合成、星等换算或消光建模。传数组时，按**最终恒星行顺序**提供数据，扩大视图时也一样。提供 `sim=` 时也可给出已存恒星字段名。若形成时刻是物理时间且给出 `time=`，星龄默认取两者之差。若保存的是膨胀因子，请独立计算并提供星龄。以下调用假定所列字段已经存在。

```python
pop = viz.stellar_maps(
    parts, sim=sim, view=(1, -2, 0.5), components="total",
    columns={"luminosity": "light", "metallicity": "metals", "age": "ages"},
    fields=("luminosity", "velocity", "dispersion", "age", "metallicity", "effective_count"),
    weight="luminosity", sigma=1.3, min_effective=6,
)
```

`mass` 的单位为每像素 Msol，`surface_density` 为 Msol/kpc²，`luminosity` 保持输入单位。平均量使用基础权重与成员权重的乘积，分子和分母分别平滑。速度弥散是总体标准差，单位为 km/s。平滑同时合并像素内与像素间的方差，可能包含未分辨的旋转。没有权重时均值和弥散为 NaN。

测量光度或以光度加权时，`pop["luminosity_budget"]` 沿用质量收支约定。总光度栏计入画幅以外的恒星。配准视图的源总量必须一致。请采用相同波段、零点与恒星族模型。积分光度相符本身不能保证输入的是同一批恒星。

对某个输出像素，记 `a_i` 为第 i 颗星计入成员权重及像素响应后的贡献。有效粒子数为 `(Σ a_i)² / Σ a_i²`，无通量时为零。同一颗星反射回来的贡献先合并。`min_effective` 只遮蔽均值和弥散。平滑后的相邻像素仍有关联。

观测时刻与形成时刻在存储精度下相同时，星龄为零。观测以后的形成时刻无效。绝对星等零点一致时，可采用共同的相对光度标度。下例将无量纲形成尺度因子换算为星龄，假设平直宇宙且只含物质与宇宙学常数。请使用快照的真实参数与观测时刻，其他宇宙学模型需换用相应的宇宙时钟。将返回的字典传给 `columns=` 即可测量星龄和光度。

```python
from pynbody import units
from pynbody.array import SimArray

def population_columns(a, formation, absolute_magnitude, *, h, omega_m):
    birth = np.asarray(formation)
    upper = float(np.float32(a)) if birth.dtype == np.float32 else float(a)
    if not (0 < omega_m < 1 and h > 0 and np.all((birth > 0) & (birth <= upper))):
        raise ValueError("Check the background and stellar birth coordinates.")
    vacuum = 1 - omega_m
    h0 = 100 * h * units.Unit("km s^-1 Mpc^-1").ratio("Gyr^-1")

    def age_of_universe(x):
        return 2 * np.arcsinh(np.sqrt(vacuum / omega_m) * x**1.5) / (3 * h0 * np.sqrt(vacuum))

    age = age_of_universe(a) - age_of_universe(birth.astype(float))
    return {"luminosity": 10.0 ** (-0.4 * np.asarray(absolute_magnitude, float)),
            "age": SimArray(np.where(birth == upper, 0.0, age), "Gyr")}

columns = population_columns(1.0, [0.5, 1.0], [-5.0, -2.5], h=0.7, omega_m=0.3)
np.testing.assert_allclose(columns["luminosity"], [100, 10])
assert 7.7 < float(columns["age"][0]) < 7.8
```

### 叠加和相空间诊断

```python
colors = {"cold_disk": (0.22, 0.74, 1.0), "warm_disk": (0.26, 0.84, 0.53),
          "halo": (1, 0.83, 0.36), "bulge": (1, 0.54, 0.37)}
layers = viz.stellar_maps(parts, colors=colors, components=tuple(colors),
                          sigma=1, soft=True)
rgb = viz.stellar_rgb(layers, softening=1e6, white=1e9)
composite = viz.panels({"Components": rgb}, camera=viz.Camera.from_dict(layers.camera))
joint = viz.stellar_joint(parts, colors=colors, marginals=True, ellipses=1.5)
am = viz.stellar_phase(parts, "jz", "jp", components=("total", "halo"), soft=True)
```

`layers.band("R")` 及其他线性波段保留物理单位。`color_field` 可改用质量或光度叠色。RGB 图把各通道贡献线性相加，再做显示变换。多图比较应统一白点和软化尺度。显示色调本身不代表质量。

联合图可以在两个拟合坐标上画出每个高斯指定马氏半径的椭圆。边缘分布对显示的分箱求和。`stellar_phase` 使用两轴均有限的数据对和公共网格，包含最后一格的右端点。用 `weight="number"` 按数目统计。`jz` 相对恒星极轴定义，`jx`、`jy` 和 `j_cartesian_z` 属于输入坐标基。`circular_radius` 匹配能量。

如需绘制频率平面，请提供已有的[轨道频率测量](orbits.zh-CN.md)及原始轨道行顺序对应的 ID。以下示例假定 `freq` 含柱坐标频率比。只统计已测且两轴均有限的配对。重复 ID、未知 ID 会报错。跳过守恒检验失败或主谱线切换的行。绘图不执行轨道积分。

```python
orbit_grid = viz.stellar_joint(
    parts, "omega_phi_over_R", "omega_z_over_R", frequencies=(orbit_ids, freq),
    components="total", weight="number", marginals=True,
)
```

## 共享上游计算

```python
from pynbodyext.calculate import Pipeline

source = p.StellarKinematics()
labelled = p.StellarDecomposition("circularity", source=source)
plan = Pipeline({
    "face": viz.stellar_maps(labelled, width=24, fields="mass"),
    "edge": viz.scene(labelled).stellar_maps(width=24, fields="mass", view="edge-on"),
})
views = plan(sim)
comparison = viz.stellar_panels(views)
```

两个分支分别绑定 StellarMaps 后处理器，同一 Pipeline 执行时共享上游势场和分类。已有视图绘制时不执行计算图。扩展实时视图和按字段名取恒星族数据需使用立即求值方式。计划中的相机按值保存。可运行示例从一次合成测量输出五幅图，不需要外部数据。
