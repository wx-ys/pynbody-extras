# 从粒子分块到观测光锥

[English](grids_and_lightcones.md) · [空间网格](fields_and_dynamics.zh-CN.md) · [观测几何与射线](observations_and_flows.zh-CN.md)

按顺序运行以下五段代码。示例立方体边长 4 kpc，每立方 kpc 放置一个气体粒子。左右两半质量不同，温度与质量的乘积之和相同。示例结束时自动清理临时文件。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D

gas = pynbody.new(gas=64)
xyz = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
gas["pos"] = SimArray(xyz, "kpc")
gas["mass"] = SimArray(np.where(xyz[:, 0] < 0, 3e6, 1e6), "Msol")
gas["temp"] = SimArray(np.where(xyz[:, 0] < 0, 2e6, 6e6), "K")
gas["vel"] = SimArray(10 * xyz, "km s^-1")
x, y, z = [Bin1D(a, edges=[-2, -1, 0, 1, 2]) for a in "xyz"]
```

## 1. 不保留粒子成员表的分块剖面

对于快照，可在流水线中使用 `ChunkedProfile`，也可以直接调用。`iter_particle_chunks` 按块从快照或列映射中提取指定字段。快照读取器首次访问某字段时可能加载整列。如需限定单次磁盘读取量，把一个文件或一组分片传给 `iter_hdf5_particles`。每个原始字段都要注明单位，无量纲量填 `"1"`。单位包含 `a` 或 `h` 时，用 `conversion_context` 提供尺度因子和无量纲哈勃参数。`("pos", 0)` 表示只取位置向量的第一列。

每个轴指定一组固定边界，坐标越界或非有限的粒子会被排除。零权重粒子仍计入 `count` 和 `sum`。`m2` 是离均差平方的加权和，总体方差为 `m2 / weight`。没有正权重的箱内，均值和方差未定义。分位数、全局定心和邻域搜索需要另行处理。

```python
axes = {"x": SimArray([-2, 0, 2], "kpc")}
profile = p.ChunkedProfile(axes, ("temp", "mass"), weight_field="mass", chunk_size=16)
result = profile(gas)
np.testing.assert_array_equal(result["count"], [32, 32])
np.testing.assert_allclose(result["fields"]["temp"]["mean"].in_units("K"), [2e6, 6e6])

with TemporaryDirectory() as tmp:
    source = Path(tmp) / "gas.h5"
    with h5py.File(source, "w") as f:
        for name in ("pos", "mass", "temp"):
            f[name] = np.asarray(gas[name])
    blocks = p.iter_hdf5_particles(
        source, {"x": ("pos", 0), "mass": "mass", "temp": "temp"},
        field_units={"x": "kpc", "mass": "Msol", "temp": "K"}, chunk_size=7,
    )
    disk = p.chunked_profile(blocks, axes, ("temp",), weight_field="mass")
np.testing.assert_allclose(disk["weight"].in_units("Msol"), [96e6, 32e6])
np.testing.assert_allclose(disk["fields"]["temp"]["variance"].in_units("K^2"), 0)
```

## 2. 交换共用网格的多个场

标量场按分箱轴顺序排列，矢量场在末尾增加 xyz 分量轴。掩码为真的位置视为缺测。请为整个场指定单位和掩码。HDF5 通常同时保存 NaN 和掩码。如果这样会舍入有效整数，则保留整数类型。读取包含缺测整数的切片时，结果是带掩码的数组，单位在 `field.data` 上。使用 `field.mask` 或产品中的 `masks` 选择有效值。FITS 双精度图像会拒绝无法精确写入的整数，请改用 HDF5 保存此类标签。不确定度用标准差表示，单位须与对应场兼容。写入时使用新文件。局部读取可用 `read_fields(path, region=(slice(0, 2), slice(None)), fields=("velocity",))`。HDF5 支持只读所选切片，也支持非均匀轴。

FITS 要求等宽分箱。可选的天球映射需要 ICRS 切点的赤经、赤纬（度），对应的物理位置 `origin`（kpc，默认零点），以及每角秒对应的物理 kpc 数，后者可由 `observation_geometry` 提供。像素从零编号，第一轴向西、第二轴向北。天球图像在备用 WCS A 中保留物理坐标。PPV 立方体保留速度轴，矢量分量在原坐标系中分图保存。读回支持本包写出的未压缩图像 HDU 和旧版单场文件。

```python
plane = p.ParticleDeposit(x @ y, method="ngp")(gas)
velocity = p.ParticleDeposit(x @ y, "vel", weight_field="mass", method="ngp")
plane["velocity"] = velocity(gas)["values"]
bad = np.zeros((4, 4), dtype=bool)
bad[0, 0] = True
sigma = SimArray(np.full((4, 4), 5.), "Msol kpc^-2")
sky = {"center": (120., -20.), "angular_scale": "1 kpc arcsec^-1"}
with TemporaryDirectory() as tmp:
    for ext in ("h5", "fits"):
        path = Path(tmp) / f"fields.{ext}"
        p.write_fields(plane, path, fields=("density", "velocity"), sky=sky,
                       masks={"density": bad}, uncertainties={"density": sigma})
        maps = p.read_fields(path)
        assert maps["masks"]["density"][0, 0]
        assert maps["velocity"].shape == (4, 4, 3)
        radec = p.sky_coordinates(maps, [[0, 0], [3, 3]])
        assert radec[0, 0] > radec[1, 0] and radec[0, 1] < radec[1, 1]
```

对标量产品，`reduce_product` 在各种 HDF5 分块大小下都沿同一轴顺序计算。求和、单元等权平均和积分会把舍入补偿量保留到下一块。积分包含各单元的宽度。掩码或 NaN 会使对应输出缺测。累计使用 float64，仍有溢出的可能。

## 3. 查询自适应体网格

`LeafGrid` 先把整个盒子细分到 `min_depth`，再按粒子数细分过密单元，最深到 `max_depth`。用 `max_leaves` 限制叶数。叶表包含空单元、体积、几何计数、质量、密度和质量加权场。用 `leaf_node`、`parent`、`first_child` 和 `leaf_index` 查询层级，缺失链接记为 −1。`face_pairs` 记录共面叶对，并附有轴向和共享面积，包含精粗交界处的部分面。

默认把粒子沉积到所在叶。可用 `leaf_deposit` 在原树上添加其他场。提供平滑长度时，在叶中心计算三次样条核，乘叶体积后逐粒子归一化。若核没有覆盖任何叶中心，均匀网格回退到 CIC，混合层级回退到所在叶。该方法保持总量守恒，核积分采用近似值。点采样取所在叶的场值。梯度通过共面邻居按面积加权做最小二乘拟合，使用前请检查 `valid`。

```python
tree = p.LeafGrid([-2]*3, [2]*3, max_particles=2, max_depth=3,
                  fields=("temp", "vel"), periodic=True)(gas)
np.testing.assert_allclose(tree["mass"].in_units("Msol").sum(), 128e6)
sample = p.leaf_sample(tree, [[0.5, 0.5, 0.5]], field="temp")
np.testing.assert_allclose(sample["values"].in_units("K"), [6e6])
ray = p.leaf_ray(tree, [-2, 0, 0], [2, 0, 0], field="density")
np.testing.assert_allclose(ray["integral"].in_units("Msol kpc^-2"), 8e6)
grad = p.leaf_gradient(tree, field="vel")
assert grad["gradient"].shape == (64, 3, 3)
```

## 4. 固定视场穿过两个快照壳层

示例把两份网格视为同一个共动盒，使用很小的演示红移，让短射线穿过几个周期副本。各帧需共用世界坐标系。周期盒的共动边界须相同，副本不旋转。观测者位于红移零，位置采用共动 kpc。输入网格默认为物理坐标，转换时乘以 1 加快照红移。若已采用共动 kpc，指定 `coordinates="comoving"`。视场输入全角（度），像素在切平面上等间隔，`solid_angle` 给出各像素的立体角（sr）。

用 `lightcone_shells` 可单独查看壳层分配。在包含物质和宇宙学常数的平直宇宙中，相邻快照以共动距离中点为界，两端取最近快照，因此源红移之后的快照也可能贡献最后一段。若需自定边界，按红移递增给出从零到源红移的 `redshift_edges`，每个区间包含对应的快照时刻。

```python
regular = p.ParticleDeposit(x @ y @ z, method="ngp", periodic=True)(gas)
epochs = {9: 0., 8: 1e-6}
cosmo = {"h": 0.7, "omegaM0": 0.3, "omegaL0": 0.7}
options = dict(cosmology=cosmo, normal=[0, 0, 1], fov=10, resolution=(3, 3),
               coordinates="comoving", field="density")
cone = p.lightcone_projection({9: regular, 8: tree}, epochs, 2e-6, segments=True, **options)
np.testing.assert_allclose(cone["coverage"], 1)
assert set(cone["segments"]["snapshot"]) == {8, 9}
gap = p.lightcone_projection({9: regular, 8: None}, epochs, 2e-6, **options)
assert np.all((gap["coverage"] > 0) & (gap["coverage"] < 1))
```

### 解读投影

- 可传入快照映射、按快照号读取网格的函数，或脱离运行时的主分支 `StudyTable` 和 `label`。保留缺测快照的红移，用 `None` 表示缺失网格。若全部缺失，还需指定 `field_unit`。来源和缺失原因见 `refs`、`reasons`。
- `integral` 累加标量场值与有效路径长度的乘积。默认用共动路径，`path="proper"` 按各壳层快照的尺度因子换算物理路径。场值保留物理单位。壳内取同一时刻，不做时间插值、宇宙学暗化或光谱红移修正。
- `coverage` 是有效路径与请求路径的长度比。缺测部分留空，覆盖率为零时积分返回 NaN。比较 `shell_geometric_length` 与 `shell_valid_length` 可区分几何覆盖和有效测量。
- 按需开启 `segments`。每个穿格片段记录按 C 顺序展平的像素号、快照号、周期副本、格点或叶编号、近远端共动距离、积分长度、场值和有效性。未使用的索引为 −1。
