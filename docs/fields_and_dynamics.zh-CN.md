# 空间场与盘动力学

[English](fields_and_dynamics.md) · [物理量索引](../pynbodyext/properties/README.zh-CN.md)

依次运行下列代码即可复现。这个小样本用来核对公式和单位，不能用来确定真实星系的分辨率要求。
分析模拟时先把位置和速度移到星系静止系，令盘面为 xy，旋转轴为 +z。
示例用物理 kpc、km/s 和太阳质量。数字分箱边界跟随输入字段单位，因此请先确认快照单位。
气体在每个单元中心都有粒子，左右两半的质量密度之比为 3∶1。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext import properties as p

sim = pynbody.new(dm=1, star=12, gas=64)
sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
sim.dm["mass"][:] = 1e10
r = np.repeat([0.5, 1.5, 2.5], 4)
u = np.tile([[1, 0], [0, 1], [-1, 0], [0, -1]], (3, 1))
sim.star["pos"][:, :2] = r[:, None] * u
sim.star["vel"][:, :2] = 30 * r[:, None] * u[:, ::-1] * [-1, 1]
sim.star["vel"][:, :2] += np.tile([5, 5, -5, -5], 3)[:, None] * u
sim.star["mass"][:] = 1e6 * np.tile([3, 1, 3, 1], 3)
gas = sim.gas
gas["pos"][:] = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
gas["vx"][:] = 10
gas["mass"][:] = np.where(gas["x"] < 0, 3, 1)
gas["rho"] = SimArray(np.array(gas["mass"]), "Msol kpc^-3")
gas["smooth"] = SimArray(np.ones(len(gas)), "kpc")
gas["temp"] = SimArray(np.full(len(gas), 1e4), "K")
gas["cs"] = SimArray(np.full(len(gas), 10.), "km s^-1")
```

## 圆周速度、回转频率与盘稳定性

`RotationCurve` 默认用全部输入粒子在球内的质量，按环带中心 R 计算
$v_c^2=GM(<R)/R$。恰好在 R 上的质量不计入。若盘的自引力很强，可用
`RotationCurve(rings, method="midplane", softening="50 pc")`
调用原生引力模块。从 +x 轴开始，在盘面等间隔取 `nphi` 个方位，对有符号径向加速度求平均后计算圆速度。默认沿坐标轴取四个方向。软化长度应根据模拟选择。
示踪群体的平均流动速度在 `v_phi` 中，与圆周速度分开保存。

盘面法默认使用孤立的 `solver="direct"`。源较多时可选 `solver="tree"` 或
`solver="fmm"`，改变 `theta` 和 `multipole_order` 并与直接求和对照。
`rings.queries.rotation_curve(method="midplane", solver="fmm", ...)`
接受相同设置。这些选项和 `nphi` 进入配方及缓存键。球对称计算无需粒子求解器和方位采样。

盘内有团块时，先用直接求和在同一组圆环上比较 `nphi=4, 8, 16, 32`。若谐波阶数为采样数的整数倍，各采样点上的值可能看起来恒定。
周期求积的原理见 [Trefethen & Weideman（2014）](https://doi.org/10.1137/130932132)。
另在固定方位采样下检验引力求解精度。使用导数或[导引半径](actions.zh-CN.md)前，宜加密径向网格复算。
见[引力方法](../pynbodyext/gravity/README.zh-CN.md)。

```python
rings = Bin1D("rxy", edges=[0, 1, 2, 3])
shells = Bin1D("r", edges=[0, 1, 2, 3])
stars = FamilyFilter("star")
curve = p.RotationCurve(rings)
disc = Pipeline({
    "rotation": curve,
    "stellar": p.ToomreQ(rings, rotation_curve=curve),
    "gas": p.ToomreQ(rings, family="gas", rotation_curve=curve),
    "anisotropy": p.VelocityAnisotropy(shells).filter(stars),
})(sim)
rotation = disc["rotation"]
kappa = p.epicyclic_frequency(rotation["radius"], rotation["v_circ"])
np.testing.assert_allclose(kappa, rotation["kappa"])
np.testing.assert_allclose(disc["stellar"]["sigma_r"], 5)
assert np.isfinite(disc["gas"]["Q"]).all()
np.testing.assert_allclose(disc["anisotropy"]["beta"], 1)
```

κ² 等于 $2(v_c/R)^2 d\ln(Rv_c)/d\ln R$。仅在连续正值段内差分，
保留有符号的 `kappa_squared`。负值或导数未定义时 κ 缺测。
薄盘单组分近似下，恒星 $Q=\sigma_R\kappa/(3.36G\Sigma)$，
气体 $Q=c_s\kappa/(\pi G\Sigma)$。各组分分别计算面密度。
气体声速取输入 `cs` 字段的质量加权均方根，可以指定 `sound_speed_field`。
用 `family` 选择示踪粒子，可让两者共用全质量产生的旋转曲线。
球壳速度各向异性 $\beta=1-(\sigma_\theta^2+\sigma_\phi^2)/(2\sigma_r^2)$
使用各分量减去壳内均值后的质量加权弥散。径向弥散为零时返回 NaN。

## Fourier 模式与棒结构

环带内直接计算 $C_m=\sum_j M_j e^{-im\phi_j}/\sum_j M_j$。
`amplitude` 是模，`phase` 是复相位，`angle` 是物理方向 $-\arg C_m/m$。
数组按环带、模式排列，第二维的列号由 `modes` 决定。

```python
modes = p.FourierModes(rings, modes=(1, 2), min_particles=4).filter(stars)
shape = Pipeline({
    "harmonics": modes,
    "bar": p.BarStructure(source=modes, min_amplitude=0.2, phase_tolerance_deg=10, min_bins=2),
})(sim)
np.testing.assert_allclose(shape["harmonics"]["amplitude"][:, 1], 0.5)
np.testing.assert_allclose(shape["harmonics"]["pattern_speed"][:, 1], 30)
np.testing.assert_allclose(shape["bar"]["length"].in_units("kpc"), 3)
```

模式速度从当下粒子的角速度求相位导数，固定成员和质量，从 +x 到 +y 为正。
`inertia_pattern_speed` 对照已有的 `PatternSpeed`，还考虑半径平方权重和径向运动。
仅分析形态时可设 `pattern_speed=False`。二阶振幅峰值两侧连续达到阈值且与峰值方向
一致的环带确定棒区，方向差按 180° 折回。棒长取最外环外缘，角度和模式速度取峰值环。
`bar_structure` 可处理离线结果。旋臂和潮汐结构也可能满足这一判据，需结合图像检查。

## 按对象和时间对齐

将同一旋转曲线当作三次观测，第四次缺测。时间可替换为事件相对时间或红移。
没有指定目标时刻时使用精确并集，指定时刻时只在各对象覆盖范围内匹配，不外推或重复使用同一输出。

```python
aligned = p.align_results(
    [rotation, rotation, rotation, None],
    field="v_circ", radial=True, objects=["a", "a", "b", "b"],
    coordinates=SimArray([1, 2, 1, 2], "Gyr"),
    targets=SimArray([1000, 2000], "Myr"), tolerance="50 Myr",
)
stack = p.stack_results(aligned, groups=["low", "low"], errors="bootstrap", draws=200, seed=8)
np.testing.assert_allclose(stack.coverage[0, :, 0], [1.0, 0.5])
assert np.isnan(stack.stderr[0, 1]).all()
```

每一行有一个对象标识，`groups` 按 `aligned.objects` 的顺序为每个对象提供一个标签，
也可用（模拟，质量区间）元组。堆叠按对象等权，保留有限值个数、覆盖率和分位数。
Bootstrap 按对象重采样完整时间序列，`errors="jackknife"` 计算逐一删除对象的均值标准误。
有效对象少于两个的单元没有误差估计。

从保存的 `StudyTable` 读取时传入表和 `label`，用 `indices`、
`actual`、`reasons` 和原行的 `refs` 追溯匹配与缺测。
`radial=True` 复用 `stack_profiles` 的边界检查、`scales_kpc` 归一化和
`coarsen_to` 整箱合并约定。普通数组需预先统一各轴坐标。

## 沉积与采样

`ParticleDeposit` 默认把总量线性分配到相邻网格中心。
`values` 为总量，`density` 除以单元尺度、面积或体积。
指定权重时返回加权均值和分母 `weight`。数组顺序跟随分箱轴，矢量分量在最后。
`GridSample` 和离线的 `sample_grid` 在网格中心间插值。

```python
x, y, z = [Bin1D(axis, edges=[-2, -1, 0, 1, 2]) for axis in "xyz"]
grid = x @ y @ z
mass = p.ParticleDeposit(grid, method="cic")
speed = p.ParticleDeposit(grid, "vel", weight_field="mass")
points = [[0., 0., 0.]]
sample = Pipeline({
    "grid": mass,
    "rho": p.GridSample(points, field="density", source=mass),
    "temp": p.SPHSample(points, "temp"),
})(gas)
np.testing.assert_allclose(sample["grid"]["values"].sum(), gas["mass"].sum())
np.testing.assert_allclose(sample["rho"], [2])
np.testing.assert_allclose(sample["temp"]["values"], [1e4])
```

可用 `method="ngp"` 按所在单元累积，或在二维、三维网格上用 `method="sph"`。
离散核仅对选入网格的粒子逐个归一化，未解析的核回退到 CIC。需要计入边界外粒子时可用已有的
`bins.sph_render`。周期沉积用 `periodic=True`，周期长度为网格跨度。
`SPHSample` 直接在气体上以 $mW/\rho$ 为权重，核支撑半径为两倍平滑长度。
`coverage` 给出权重和，默认无覆盖处为 NaN。设置 `box_size` 时仅计最近周期像。

## 团块树、等值面与输运

这里的密度等值面位于 x = 0，从首个单元中心延伸到末个中心，面积为 9 kpc²。
法向默认指向标量减小的一侧。测量等温面时可将温度的质量加权网格传给
`IsoSurface`，并设 `field="values"`。

```python
mesh = p.IsoSurface("2 Msol kpc^-3", source=mass)
volume = p.SurfaceVolumeFlux(source=Pipeline({"surface": mesh, "velocity": speed}))
flux = p.SurfaceMassFlux(source=Pipeline({"surface": mesh, "density": mass, "velocity": speed}))
geometry = Pipeline({
    "groups": p.GridClumps([1, 2], source=mass),
    "mesh": mesh, "transport": flux,
})(gas)
tree = p.clump_tree(geometry["groups"])
assert tree.children(1) == (2,) and tree.mask(2).sum() == 32
np.testing.assert_allclose(geometry["mesh"]["area"].in_units("kpc^2"), 9)
np.testing.assert_allclose(geometry["transport"]["net"].in_units("Msol km s^-1 kpc^-1"), 180)
```

`clump_tree` 同时支持 `ParticleClumps`。网格阈值含等号，可选 6、18、26 邻接。
等值面用四面体内线性插值，跳过数据不全的单元。零厚度脊上的相反面片相互抵消。周期网格需先展开目标区域。
也可用 `triangular_surface(vertices, faces)` 输入自定义三角网格，顶点次序按右手定则确定法向。
`surface_volume_flux(mesh, velocity)` 在面心计算速度与面积矢量的点积，得到体积通量。
`surface_mass_flux(mesh, velocity, density=rho)` 还需要质量密度。两种计算器在执行前检查输入名称。
有效的零密度得到零质量通量。输入缺失或失败时不能切换物理量。需要同时查看独立成功输出与失败信息时，
在外层 Pipeline 上使用 `run(errors="collect_partial")`。直接取值遇到已收集的错误将抛出异常。
流入为负，流出为正。弯曲表面应加密网格检查收敛性。

裸阈值沿用场原有尺度。构造 `IsoSurface` 或 `GridClumps` 前，把共动量绑定到自己的快照。
配方保留物理阈值，释放快照后仍可回放。用场数组的顶层掩码表示缺失，避免嵌套带掩码的块。
树保留独立的标签副本，修改分组后需重新建树。版本与回放规则见 [ADR-099](adr/0099-grid-and-surface-geometry.md)。

## 分块读写、FITS 坐标与功率谱

HDF5 文件每次存一个标量场，保留分箱边界和单位。沿 z 积分时按各单元实际厚度加权。
若速度通道已经存有积分量，请用 `reduction="sum"`。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

product = sample["grid"]
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "density.h5"
    p.write_product(product, path, field="density", chunks=(2, 2, 2))
    half = p.read_product(path, region=(slice(0, 2), slice(None), slice(None)))
    assert half["density"].shape == (2, 4, 4)
    column = p.reduce_product(path, "z", reduction="integral")
    np.testing.assert_allclose(column.in_units("Msol kpc^-2")[:, 0], [12, 12, 4, 4])
    p.write_fits(product, Path(tmp) / "density.fits", field="density")
spectrum = p.power_spectrum(product, field="density")
np.testing.assert_allclose(spectrum["variance"].sum(), 1)
```

可将返回单个块的函数作为 `values` 传给 `write_product`，函数接收全局切片元组。
`iter_product_chunks` 逐块返回全局切片和局部结果，也可读取 `write_ppv` 文件。
FITS 仅支持等距线性坐标，第一轴对应第一个分箱轴，首像素对应首个单元中心。
按 C 顺序读出的数组维度逆序。导出不假定天球投影或观测者参考系。

功率谱要求等距直角空间网格。默认减均值，用角波数 $k=2\pi/\lambda$，
`power` 为壳层内 $V|\mathrm{FFT}/N|^2$ 的均值，V 是网格的物理测度，N 是单元总数。
默认波数范围内各壳层 `variance` 之和等于原场方差。可通过 `PowerSpectrum`
接入计算图。频率分箱按块处理，输入场和实数 FFT 结果仍需放入内存。
对周期速度矢量场，可用 [`velocity_spectrum`](simulation_measurements.zh-CN.md) 分离压缩与旋转能量。
在相同的非零波数壳层上，三分量方差之和的一半就是该壳层的单位质量动能。
