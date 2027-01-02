# 从模拟粒子到可比较的物理量

[English](simulation_measurements.md) · [物理量索引](../pynbodyext/properties/README.zh-CN.md)

以下五段示例可以分别运行。用现有筛选和变换选定粒子族、处理周期边界、移到测量中心并扣除系统速度。粒子计算器可以放入 `Pipeline` 或 Study。对离线数组的计算保留输入顺序，单位约定见各函数说明。

## 多波段光度与等亮度区域

```python
import numpy as np
import pynbody
from pynbodyext.properties import StellarPhotometry, isophote_shape, stack_profiles

stars = pynbody.new(star=4)
stars["pos"].units, stars["mass"].units = "kpc", "Msol"
stars["x"][:] = [1, 2, 3, 4]
stars["mass"][:] = 1
stars["blue"] = np.array([6., 2., 1., 1.])
stars["red"] = np.array([1., 1., 1., 1.])
phot = StellarPhotometry(("blue", "red"), [0, 2.5, 5])(stars)
np.testing.assert_allclose(phot["r50"], [1, 2])
stack = stack_profiles([phot, None], "color")
assert stack.values.shape == (3, 2, 1)
shape = isophote_shape([[2., 2.], [0., 0.]], 1)
np.testing.assert_allclose([shape["area"], shape["axis_ratio"]], [2, 0.5])
```

- `StellarPhotometry` 默认使用当前 xy 平面内的投影半径，`projected=False` 改用三维半径。输入为同一测光系统的线性光度，或用 `magnitudes=True` 指定星等。线性输入可用 `zero_points` 指定在首波段单位下的零点。
- R₂₀、R₅₀、R₈₀ 取累计光度首次达到相应份额的采样半径，同半径粒子一起计入。集中度为 5 log₁₀(R₈₀/R₂₀)，`half_light_to_mass` 为半光与半质量半径之比。半径使用整个输入选区，径向箱只限定分环光度，末箱包含右端。星等的形状为波段 × 环，颜色按相邻波段前减后计算。`stack_profiles` 会把环移至首个样本维并核对波段顺序。
- `isophote_shape` 接收图像的行 y、列 x 数组和可选的 `x_edges`、`y_edges`。用阈值选取所有不低于该值的像素，给出 `upper` 可选亮度带 [下限, 上限)。按像素矩形面积及其二阶矩求几何椭率 1−b/a，圆形区域的位置角无定义。

## 自由落体、迭代解绑、风和投影孔径

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import (
    DirectionalCGM, FreeFallProfile, GasAperture, GasProjection,
    IterativeUnbinding, WindProfile,
)

s = pynbody.new(gas=4, dm=1)
s["pos"].units, s["vel"].units, s["mass"].units = "kpc", "km s^-1", "Msol"
s["mass"][:] = [1, 1, 1, 1, 1e10]
gas = s.gas
gas["x"][:] = [-0.5, 0.5, -1.5, 1.5]
gas["vx"][:] = [-10, 20, 2, 1000]
gas["tcool"] = SimArray([1, 2, 1, 3], "Gyr")
gas["temp"] = SimArray([1e4, 1e4, 1e5, 1e5], "K")
gas["rho"] = SimArray(np.ones(4), "Msol kpc^-3")
gas["power"] = SimArray(np.ones(4), "erg s^-1 kpc^-3")
edges = [0, 1, 2]
gravity = FreeFallProfile(edges, cooling_time_field="tcool")(s)
np.testing.assert_allclose(gravity["enclosed_mass"], [1e10, 1e10 + 2], rtol=1e-15)
core = IterativeUnbinding(method="direct", softening="0.01 kpc")(s)
assert core["converged"] and core["bound"].sum() == 4

grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-1, 1])
maps = GasProjection(grid, emissivity_field="power", sz=False)
result = Pipeline({
    "aperture": GasAperture(source=maps, radius=3, r500=5),
    "wind": WindProfile(edges, axis=(1, 0, 0), v200=100, min_v200=0.1),
    "cgm": DirectionalCGM(edges, [[1, 0, 0], [-1, 0, 0]], [2*np.pi, 2*np.pi]),
})(gas)
np.testing.assert_allclose(result["aperture"]["xray"]["integral"], 4)
np.testing.assert_allclose(result["cgm"]["candidate_radius"], [1, 1])
```

- **引力与冷却**　给 `FreeFallProfile` 包含所有引力组分的选区。默认按 M(<r) 和平均包围密度计算 √(3π/32Gρ̄)，`boundary="inclusive"` 使用 M(≤r)，`definition="local"` 使用 √(2r³/GM)。省略边界可返回逐粒子结果。分箱时 `cooling_to_free_fall` 为质量加权冷却时间除以箱中心的自由落体时间。`mean_cooling_to_free_fall` 和 `ratio_of_means` 分别为逐粒子比的均值与均值之比，后两项使用两种时间都有定义的相同气体样本。
- **解绑**　`IterativeUnbinding` 使用已有的原生引力求解器，适用于已展开的孤立候选系统。每轮对保留成员重算质心速度和自势，以完整比势、质心系比动能和可选的气体比内能之和判定。同步去除比能非负的成员，直至稳定、全部移除或达到迭代上限。检查 `converged`、`removed_at` 和 `specific_energy`。临界成员可用直接求和复查。
- **流率**　`WindProfile` 的第二维依次是双极锥和赤道带。速度阈值取 `vmin` 与 `min_v200 × v200` 的较大值。默认不加哈勃流，按需给 `hubble_rate`。流入质量为负，流出为正，动量通量均为正或零。出流速度分位数分别按质量和 m vᵣ 加权。`line_of_sight` 另返回同一选区的有符号视线速度分位数。
  默认 `percentile_method="inverted_cdf"` 取累计权重达到目标比例的第一个速度。选 `"interpolated"` 可用平移后的累积权重插值。两者都先合并同速权重。按球壳和角区读取 `uncertain_count` 与 `uncertain_mass`（Msol）可核对速度筛选前投影符号未分辨的样本。详见 [ADR-100](adr/0100-formation-and-wind-budgets.zh-CN.md)。
- **方向**　`DirectionalCGM` 将气体分配至最近的指定方向，按质量求各壳各方向均值。给定立体角决定覆盖率和候选边界票数。默认找最强相邻倍数跳变，`threshold` 模式找首次跨越。不会跨过空壳。候选边界仍需其他物理量确认是否为激波。
- **孔径**　`GasAperture` 接收 `GasProjection`，离线用 `gas_aperture`。假设像素内均匀，按圆与像素相交面积分摊已有 X 射线光度，对 y 和有符号的 ΔT/T 乘物理面积后求和。热和运动学 SZ 积分单位为 kpc²。峰位取面亮度最大像素的中心，质心用相交区域的一阶矩。运动学信号仅在定位时取绝对值。可用 `r500` 归一化偏移。无覆盖与零信号分开处理，不外推未覆盖面积。

## 粒子归属、目录匹配和周期聚类

```python
import numpy as np
from pynbodyext.properties import (
    crossmatch_catalogues, external_matches, map_tracer_parents, particle_membership,
    periodic_correlation, neighbour_red_fraction, zoom_contamination,
)

members = particle_membership(
    np.arange(5), family_size=5, fof_offsets=[0], fof_lengths=[4],
    subhalo_offsets=[0, 2], subhalo_lengths=[2, 1], central_subhalos=[0],
)
np.testing.assert_array_equal(members.clean(fof=0), [True, True, False, True, False])
parents = map_tracer_parents(
    [90, 91], [12, 12], {"gas": [10, 11, 12, 13, 14]}, membership={"gas": members},
)
assert [p.category for p in parents] == ["satellite", "satellite"]
zoom = zoom_contamination([1, 2], [9, 1], [False, True], [0, 3])
np.testing.assert_allclose(zoom.low_over_total, [0.1])

pairs = crossmatch_catalogues({"A": [10, 11], "B": [12]}, {"C": [10, 11], "D": [13]})
assert pairs.pairs[0].mutual_best and pairs.unmatched_left == ("B",)
links = external_matches([("A", "C")], left_ids=["A"], right_ids=["C"],
                         source="paired runs", version="v1")
assert links.pairs[0].shared is None
pos = [[0, 0, 0], [9.5, 0, 0], [4, 0, 0]]
corr = periodic_correlation(pos, [0, 1], boxsize=10)
red = neighbour_red_fraction(pos, [True, False, False], [0, 1], boxsize=10)
assert corr.count[0] == 1 and red.fraction[0] == 0.5
```

族内行号、粒子编号和目录行号各自独立。`particle_membership` 要求同一完整粒子族的连续半开区间。缺失行传 −1。可区分中央、卫星、FoF 弥散、FoF 外和未知。`clean` 去掉卫星与未知项。`zoom_contamination` 需显式低分辨率标记，分别返回低/高、低/总质量比以及最近低分辨率粒子。`map_tracer_parents` 只关联给定帧的整数编号。多条示踪粒子指向同一父粒子时，父质量只能累加一次。

`crossmatch_catalogues` 要求两侧共享粒子编号体系，每侧成员互斥。输出稀疏交集、双方覆盖率、最佳和并列标志。双向最佳可能并列。没有共同成员时保留未匹配状态。无共同编号时给 `external_matches` 提供来源、版本和两侧完整对象集合。

相关函数限完整周期立方盒，最大间距为半个盒长。自相关只计无序对，互相关只有在同时提供两侧身份时才去除相同对象。均匀期望用合格配对总权重乘球壳体积分数。邻居红星系比例使用有向对，红色标签属于被计数的邻居。`divisions=2` 按八个子立方体做空间 jackknife，每轮同时排除两个端点中有任一落入该区域的配对。

## 黑洞功率、吸收线与柱密度分布

对双态反馈，请比较 `selection_ratio` 与 `threshold`。`at_transition` 标记数值上无法分辨的临界样本，这些样本按含等号的规则进入高态。跨标定比较功率前先检查 `high_state`。Bondi 选态比可以与始终使用实测流入率的 `eddington_ratio` 不同。详见[ADR-101](adr/0101-crossings-and-feedback.zh-CN.md)。

```python
import numpy as np
from pynbodyext.properties import (
    absorption_line, black_hole_accretion, column_density_distribution,
    sightline_absorption, voigt_spectrum,
)

bh = black_hole_accretion(
    [1e8], [0.01], radiative_efficiency=0.1, coupling=0.05,
    bondi_rate=[0.001], transition=(0.002, 1e8, 2, 0.1), low_efficiency=0.2,
)
assert not bh["high_state"][0]
line = absorption_line([1998, 1999, 2001, 2004], [0.5, 1, 0.5],
                       rest_wavelength=1000, redshift=1)
np.testing.assert_allclose(line["rest_ew"].in_units("nm"), 0.1)
cddf = column_density_distribution([0, 1e14, 3e14, np.nan], [1e14, 2e14, 4e14], delta_x=0.5)
assert cddf["path"] == 1.5

ray = {"velocity": [0.], "particle_column": [1e14],
       "velocity_edges": [-20, 20], "velocity_column": [1e14]}
binned = sightline_absorption(ray, rest_wavelength=1000, integrated_cross_section=1e-14)
profile = voigt_spectrum(ray, np.linspace(-100, 100, 401),
                         integrated_cross_section=1e-14, sigma=5, instrumental_sigma=2)
np.testing.assert_allclose(np.sum(profile["optical_depth"]) * 0.5, 1)
```

`BlackHoleAccretion("BH_Mass", "BH_Mdot", radiative_efficiency=0.1, coupling=0.05)` 适用于已选出的黑洞。数组版本使用线性质量与实际流入率，裸数按 M☉、M☉/yr。按完全电离氢的汤姆孙散射计算爱丁顿光度。总辐射光度为 ε Ṁ c²，高态反馈为其耦合份额。可选 `transition=(归一化, 基准质量, 指数, 上限)` 的阈值为截顶幂律。若给出 Bondi 率，仅用其相对爱丁顿率判断模式。达到阈值为高态，低态按 `low_efficiency × Ṁ c²`。输出是瞬时模型功率，沉积能量还需要实际事件记录。气体磁压、等离子体 β 和阿尔芬速度沿用 [MagneticDiagnostics](environments_and_spectra.zh-CN.md)。

`absorption_line` 输入观测波长边界和静止波长，裸数按 Å。输入归一化透射率或光深。在真实通道宽度上积分吸收深度，除以 1+z 得静止系等值宽度。使用线性光学速度约定。Δv₉₀ 为 95% 与 5% 累积速度之差，箱内按常数密度，默认按吸收深度加权。用 `weight="optical_depth"` 改按光深加权。完全饱和的零透射通道需提供有限光深才能采用此权重。

`SightlineAbsorption(source=ray_calculator, ...)` 直接接收带速度通道的 `Sightline`。线强为速度积分截面（cm² km/s），箱光深等于柱密度乘线强除以速度宽度。`voigt_spectrum` 使用各粒子的速度与柱密度计算采样点上的 Voigt 轮廓。给出高斯标准差、可选洛伦兹半高半宽和仪器高斯标准差，均为 km/s。纯热展宽取 σ² = kᵦT/m。仪器作用于透射谱，要求等间隔采样。网格须分辨最窄谱线并预留两端余量。示例的线强为演示参数。

柱密度分布使用具有代表性的视线，一条视线一个柱密度及其吸收距离 ΔX。密度为计数除以 ΣΔX 和线性 ΔN。测得零值及箱外值仍贡献路径，缺测不贡献。单晕切片不能代表宇宙学样本。

## 周期网格的速度能谱

```python
import numpy as np
from pynbodyext.properties import velocity_spectrum

x, y, z = np.indices((9, 7, 8))
velocity = np.zeros((*x.shape, 3))
velocity[..., 0] = 2 * np.sin(2 * np.pi * x / 9)
velocity[..., 1] = 4 * np.cos(4 * np.pi * z / 8)
power = velocity_spectrum(velocity, 2*np.pi, [0, 1.5, 2])
np.testing.assert_allclose(power["longitudinal_energy"], [1, 0], atol=1e-25)
np.testing.assert_allclose(power["transverse_energy"], [0, 4], atol=1e-25)
```

输入形状为 (nx, ny, nz, 3)，单位为 km/s。盒长可按三个方向分别提供，单位为 kpc。角波数按 2π/L 计。每箱为体积加权的单位质量能量之和。纵向与横向分别对应压缩和旋转分量。奈奎斯特坐标对不可区分的正负号取平均。零频能量单列，超出分箱范围的非零模式记为 `excluded_energy`。默认扣除均值，`total_energy` 可与速度涨落平方的体积均值之半核对。调用方负责将粒子映射到均匀周期网格。
