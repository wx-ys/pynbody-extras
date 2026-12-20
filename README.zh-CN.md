# pynbodyext：pynbody 的扩展与工具

[English](README.md) | [简体中文](README.zh-CN.md)

`pynbodyext` 通过可组合的 calculator、分箱 profile 和可直接发布的二维图来扩展
[pynbody](https://github.com/pynbody/pynbody)。

**注意：项目仍在积极开发中，欢迎反馈和贡献！**

[代码导航](pynbodyext/README.md) · [导入路径迁移](docs/adr/0032-flat-packages-and-sql-backends.md) · [SQLite 与 PostgreSQL](docs/database.zh-CN.md#选择后端)

## 保存与复用结果

已有加载的 `sim` 和构建好的 `calculator` 时：

```python
import pynbodyext as pe

with pe.Database("analysis.sqlite") as db:
    with db.use(mode="auto"):
        result = calculator.run(sim)
```

也可以先计算，再调用 `result.save(db)`。通过 `db.snapshots`、`.results`、
`.halos` 浏览已保存对象，用 `.load()` 重载粒子。
[使用指南](docs/database.zh-CN.md) · [可运行示例](docs/database_quickstart.py)。


## 安装

需要 Python >=3.11、pynbody >=2.8.0。不再支持 Python 3.10；
pynbody 版本下限包含非立方 SPH 网格的修复（BUG-0002）。

从源码安装完整版本时，同时提供两个本地项目，确保 pip 使用当前 checkout 的 core。
完整安装包含 SQLAlchemy 和 ORM：

```bash
git clone https://github.com/wx-ys/pynbody-extras.git
cd pynbody-extras
python -m pip install -e . -e './packages/pynbodyext[image]'
```

不需要 SQLAlchemy 的纯计算安装应使用新环境，仅安装根 core 项目：

```bash
python -m pip install -e .
# 可选 adaptive binning：
python -m pip install -e '.[image]'
```

`pynbodyext-core` 独占所有 Python、native、CSS 文件（包括可选的 ORM 代码）。
`pynbodyext` 是纯元数据完整发行包，强制依赖精确同版本 core 与 SQLAlchemy >=2.0。
Python 导入路径仍为 `pynbodyext.*`。两者都提供 image、store、postgres、dev、bench extras。
postgres 增加 SQLAlchemy 和 psycopg 3。
image 增加 powerbin，core 的 store 增加 SQLAlchemy。现有完整环境安装 core 不会自动
移除 SQLAlchemy；`--no-deps` 不是轻量安装方式。发行名称已批准，但不代表已经发布到
registry；仅安装 `./packages/pynbodyext` 可能从索引查找 core。

安装本地产物时，在同一条 `python -m pip install` 命令中提供匹配的 core 和 full
wheel 绝对路径；sdist 也需同时提供匹配产物及本地 `--find-links` 目录。
旧单发行包 `pynbodyext` 的 RECORD 仍拥有 import 文件，迁移时应**先卸载旧包，再安装
新的一对发行包**；同版本 `--upgrade` 可能不做任何更改。
见[安装证据与迁移命令](docs/design/installation-matrix.md)。

C++17 编译器用于构建可选的 native 扩展（`pynbodyext._native`），
gravity 求解器和 `bins["vcirc"]` 需要它；没有编译器时会跳过这个扩展，这些功能
不可用。编译器支持 OpenMP 时构建会启用多线程，否则为单线程。在 macOS 上，
Apple clang 需要 Homebrew 的 OpenMP 运行库才能多线程构建：

```bash
brew install libomp   # 会被自动找到；也可以设置 LIBOMP_PREFIX=/path/to/libomp
```

设置 `PYNBODYEXT_OPENMP=0` 可强制单线程构建。构建时会打印实际使用的 OpenMP 配置。

在仓库根目录使用 uv 即可安装 SQLAlchemy 和开发工具，PowerShell、Ubuntu 和 macOS 可使用同一组命令。若 Windows 默认编码为旧代码页，请先在当前 PowerShell 会话中执行 `$env:PYTHONUTF8 = "1"`，让 pynbody 2.8 正确读取 UTF-8 配置。无需额外的符号链接权限。

```sh
uv sync --frozen --all-packages --all-extras
uv run --no-sync python -c "from pynbodyext import Database"
uv run --no-sync python -m pytest -m "not data"
```

Ubuntu 或 macOS 上也可用 Make 开发。

```bash
make setup      # uv 管理的 .venv（由 .python-version 固定）、全部 extras、git hooks
make check      # lint + typecheck + 快速测试；不下载 testdata
make test-all   # 全量测试；首次运行会下载约 1.1 GB 的 pynbody testdata
```

如果还没有 [uv](https://docs.astral.sh/uv/)，请先安装。
`make setup` 还会安装固定 Python 与 Git hooks。轻量 uv 源码环境使用
`uv sync --locked --package pynbodyext-core --no-default-groups`，不请求 store extra。
修改唯一版本源 `pynbodyext/__init__.py` 后，先运行
`python scripts/sync_distribution_versions.py`，再运行 `uv lock`，并同时重建两份发行；
`make check` 检查生成元数据与锁文件是否同步。
架构词汇和测试所约束的不变量在 [`CONTEXT.md`](CONTEXT.md)。
工作项和跨设备交接在 [`docs/README.md`](docs/README.md)；
当前队列在 [`docs/work/INDEX.md`](docs/work/INDEX.md)。

---

## 快速开始

以下示例假设 `sim` 是已经加载的 `pynbody` snapshot。

### Calculator

Properties、filters 和 transforms 都是惰性组合对象：构建一次图，可以在任意多个
snapshot 上求值。

```python
import numpy as np

from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamContain, ParamSum
from pynbodyext.transforms import ShiftPosTo, WrapBox

# 30 kpc 内恒星的一半质量半径，使用 wrapped、centre-shifted 坐标
re = ParamContain(0.5).filter(Sphere("30 kpc") & FamilyFilter("star")).transform(
    WrapBox().then(ShiftPosTo("ssc"))
)

re(sim)                              # 求值：半质量半径
stellar_mass = ParamSum("mass").filter(FamilyFilter("star"))
stellar_mass / (4 * np.pi * re**2)   # 算术运算构建新的 calculator，调用时求值
```

调用 calculator 返回值；`run(...)` 返回完整执行结果——树、耗时、警告：

```python
res = re.run(sim, progress="node", perf_memory=True)   # 值 + 树、耗时、警告
print(res.value, res.report_summary())
```

`re.dependency_tree` 不运行计算，直接打印图本身：

```
ParamContain(0.5, "r", "mass")<prop>
├─ TransformChain<trans>
│  ├─ WrapBox(None, "minirange")<trans>
│  └─ ShiftPosTo("ssc")<trans>
│     └─ CenPos("ssc")<prop>
└─ AndFilter<filt>
   ├─ Sphere("30 kpc", (0, 0, 0))<filt>
   └─ FamilyFilter("star")<filt>
```

一个 calculator 可以复用为另一个 calculator 的输入：上面的 `re**2` 是
calculator 值输入，运行时自动解析，不需要手动安排计算顺序。

### 球壳流率与粒子 ID

在已对准星系中心并扣除系统速度的快照上，可以测量气体通过球壳向外流动的速率。
下面还演示了如何按 ID 查找粒子。

```python
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import RadialMassFlux
from pynbodyext.util.arrays import match_ids

outflow = RadialMassFlux("9 kpc", "11 kpc", direction="outflow").filter(FamilyFilter("gas"))
rate = outflow(sim)  # Msol/yr
i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
assert i.tolist() == [2, 0, 2] and j.tolist() == [0, 2, 3]
```

球壳包含内边界，排除外边界。流入为负，流出为正，默认的 `direction="net"` 将两者相加。
`match_ids` 要求参考 ID 唯一，按查询顺序返回两侧索引，保留重复查询并跳过缺失项。

### 气体输运、角动量与自束缚能

`RadialTransport` 按球壳和温度分相测量气体、金属质量及动能通量。`SpinProfile` 比较气体或暗物质
相对恒星的旋转方向。`SelfBinding` 估计孤立选区的总能量。
[星系分析示例](docs/galaxy_diagnostics.zh-CN.md) 将三种测量组合起来，并用 `spin_flips` 追踪主分支上的恒星盘翻转。

### 热气体、投影信号和粒子历史

在同一条管线内组合 `CGMProfile` 与 `GasProjection`，可以对照不同温度相的气体与 X 射线、SZ 投影图。
[气体和演化史示例](docs/gas_and_histories.zh-CN.md) 还展示如何约束粒子返回时间、
定位标量跨越阈值的区间和比较并合前后的测量值。

### 恒星形成、盘风与投影测量

[恒星形成与反馈示例](docs/formation_and_feedback.zh-CN.md) 从恒星初始质量计算近期形成率和盘风质量负载，
并演示孔径运动学、离子柱密度、热气体温度估计、并合前后对齐和持续淬火判定。

### 粒子分块、自适应网格和观测光锥

[粒子与网格示例](docs/grids_and_lightcones.zh-CN.md) 展示如何分块读取 HDF5 并计算固定分箱剖面，
交换带天球坐标的多场产品，采样自适应体网格，以及沿快照壳层积分并检查覆盖率。

### 投影观测量、流动和分箱统计

[观测与流动示例](docs/observations_and_flows.zh-CN.md) 介绍 X 射线通量、弱透镜、盘磁场、
宇宙线分压、流线、斜投影、激波跃变、密度加权速度谱、同址极值和条件分布。

### 气体环境史、团块稳定性与输运

[气体分析示例](docs/gas_dynamics.zh-CN.md) 演示如何转换组分和冷却字段、沿轨迹积分冲压、
检验 Jeans 分辨率、筛选团块、测量局地压力平衡并计算穿过曲面的通量。

### 空间场与盘动力学

[可运行示例](docs/fields_and_dynamics.zh-CN.md) 从盘稳定性与棒结构测量出发，
按对象和时刻堆叠剖面，再从气体粒子构建网格、测量曲面通量并局部读取数据立方。

### 星系环境与光谱

[星系环境与光谱示例](docs/environments_and_spectra.zh-CN.md) 测量化学丰度、晕内压力支撑、
卫星冲压和近邻环境，并将气体团块、速度梯度和磁场与 PPV 数据立方、有限视线及多能段 X 射线图对照。

### 模拟测量

[可运行的测量示例](docs/simulation_measurements.zh-CN.md) 覆盖多波段光度半径、气体孔径、方向分辨的风与自由落体时间，
并演示目录匹配、周期聚类、黑洞功率、吸收线和速度能谱。

### 星系样本比较

[星系样本示例](docs/galaxy_populations.zh-CN.md) 从分层抽样、对照匹配和周期邻域出发，
计算质量函数、淬火比例和叠加剖面，并演示椭球壳形状、共转动能、元素丰度、
主分支质量组装与粒子首次落入的测量方法。

### 星系结构与演化

先选定孔径，将星系中心移到原点，然后在同一参考系中测量恒星转动惯量和主轴。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import InertiaTensor, PrincipalAxes

tensor = InertiaTensor().filter(FamilyFilter("star"))
shape = Pipeline({"I": tensor, "frame": PrincipalAxes(source=tensor)})
result = shape(sim)
moments, axes = result["frame"]
```

每颗粒子对当前原点的惯量贡献为 `m (|r|² Id − r rᵀ)`。
`result["I"]` 和按升序排列的主惯量均以 M☉ kpc² 为单位。
列向量 `axes[:, i]` 对应 `moments[i]`。主轴构成右手标准正交基，
轴的正负号可变，重根对应子空间内的方向不唯一。若需临时平移中心，请将变换施加到整个 Pipeline。

在分割后的星系图像上，默认输入每像素的线性通量。输入面亮度时，
两个方法都可传入 `surface_brightness=True`，按像素面积积分。

```python
import numpy as np
from pynbodyext.plot.image import ImageData

image = ImageData(np.array([[1, 0], [0, 3]]))
segment = np.ones(image.shape, dtype=bool)
stats = image.process.morphology
print(stats.gini(mask=segment), stats.m20(mask=segment))  # 0.83333, -0.60206
```

掩码为 True 且数值有限的像素参与测量。Gini 使用通量绝对值，至少需要两个像素。
M20 要求通量非负，使用单位相容的像素中心坐标计算二阶矩。
从最亮像素开始按整像素累加，达到总通量的 20% 时纳入所有同亮度像素。
总通量为零时无法测量，总二阶矩为零时 M20 无定义。

运行[四粒子示例](docs/galaxy_quickstart.py)，可以[按红移比较两条时间轴](docs/database.zh-CN.md#按红移比较两条时间轴)、
设置每批粒子数预算并绘制 SubLink 并合树。

### Profile

`Bin1D`（以及用于第二轴的 `BinND`）对 snapshot 的粒子分箱；结果按名称回答每个
bin 的查询。查询写作 `"<field>.<transform>.<stat>@<weight>"`，除 field 外都可
省略——所以 `"vz.abs.mean@mass"` 是 *每个 bin 里 |vz| 的质量加权平均*。

```python
from pynbodyext.calculate import Bin1D
from pynbodyext.filters import FamilyFilter, Sphere

# 半径方向 20 个等数量 bin，到 30 kpc（mode 可选 "linear"、"log" 或
# "equaln"；也可以用 edges=、lows=/highs= 给显式 bin）
r = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=20, mode="equaln")
profile = r(sim)

profile["count"]              # 每个 bin 的粒子数
profile["vz.mean"]            # vz 数组的 mean
profile["vz.abs.mean@mass"]   # 先变换 |vz|，再做质量加权平均
profile["vz.sum@mass"]        # 视线方向动量
profile["vz.disp@mass"]       # 质量加权总体速度弥散
profile["enclosed_mass"]      # 累积至各壳层的包围质量
profile["mass.sum"].plot()
(profile["mass.sum"] / profile["count"]).plot()  # 算术运算保持类型：仍然是 map

profile.star                  # 同样的 bin，只取恒星粒子
profile[Sphere("30 kpc") & FamilyFilter("star")]  # 同样的 bin，取一个子集

# 两个轴组成 map：同样的查询，每个 cell 一个答案
bins2d = (Bin1D("x", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="x")
          @ Bin1D("y", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="y"))(sim)
```

统计量有 `sum`、`mean`、`median`、`rms`、`disp` 和百分位（`pXX`）。
加权求和的单位是字段单位乘以权重单位。归一化统计保留变换后的字段单位。
一维 `enclosed_mass` 累积时，空壳贡献为零，空壳自身的 `mass.sum` 仍为 NaN。
有粒子的壳层若含无效质量，异常值会继续传播。

变换先作用于每个粒子的数值。`abs` 保留单位，`square` 和 `sqrt` 沿用 pynbody 的单位运算。
`log` 和 `log10` 以当前输入单位的一个单位量为基准，结果无量纲。跨快照比较对数时，
应先将输入字段换算到相同单位。

用 SPH kernel 平滑粒子，而不是把粒子数进 cell，用的是同一套查询；这样在 bin
稀疏的地方 map 仍然平滑：

```python
bins2d.sph_render["mass.sum"]         # 每个 cell 的质量，kernel 平滑，单位相同
bins2d.s.sph_render["count"]          # 只取恒星；是分数——这是 kernel count
bins2d.sph_render["vz.abs.mean@mass"] # 先变换 |vz|，再做质量加权平均
bins2d.sph_render["vz.median"]        # 分位数：kernel 触及的每个粒子
bins2d.sph_render["mass.sum.density"] # 派生密度，先平滑再求比值
bins2d.sph_render["gas_fraction"]     # 声明 allow_sph=True 的派生属性
```

需要两个或三个不同的空间轴，各轴等间距。pynbody 的 C 渲染器累加
`count`、`sum`、`mean`、`rms`。弥散与分位数分行处理核覆盖到的邻居。
每个单元分别扣除局部速度均值，能保留大整体速度下的微小弥散。
当核覆盖很密集时，计算会消耗更多时间和内存。派生
密度（`mass.sum.density`）和声明 `allow_sph=True` 的属性（`gas_fraction`、
`number_density`）用同样的方式回答：把它们自己的定义重新跑在平滑查询上。每个
粒子都需要 smoothing length；如果 snapshot 的 families 不是都带这个 block——
比如 gas 加 collisionless stars——就用 `bins2d.sph_render(smooth="kdtree")`，
它按 pynbody 自己的 `rho` 的方式推导。这个 view 可以调用：传入 `kernel`、
`smooth_floor`、`wrap`、`smooth` 中的任意参数即可得到配置好的 view，结果会像
默认 view 一样缓存。

### 图像后处理与可视化

两个轴组成 map；`bins2d["query"].image` 是其中一个查询的 `ImageData`——值加上
bin edges、单位和标签。`image.display.*` 负责显示，`image.process.*` 负责处理。

```python
from pynbodyext.plot import image

bins2d.imshow("mass.sum", log=True, colorbar=True)           # 一行代码：分箱数组 -> 画出的 map

mass = bins2d["mass.sum"].image
smoothed = mass.process.smooth.gaussian(fwhm=1.0)            # NaN 感知，fwhm 使用轴单位
observed = smoothed.process.psf.convolve(fwhm=3.0)           # 望远镜会看到的样子
detected = observed.process.noise.poisson(exposure=0.05, rng=1)       # 带种子，可 mask
restored = observed.process.psf.wiener(image.gaussian_psf(fwhm=3.0))  # 再还原

velocity = bins2d["vz.mean"].image                           # 速度图
binned = velocity.process.adaptive.bin(bins2d["mass.sum"], target_nbins=200)
binned.display.imshow(cmap="sauron", symmetric=True, colorbar="bottom")
velocity.display.contour(levels=[-100, 0, 100], colors="w")  # 画在同一组 axes 上

gas, dm = bins2d.gas["mass.sum"].image, bins2d.dm["mass.sum"].image   # 两张图，一个 figure
gas.process.compose.imshow(
    dm, style=image.MapStyle(cmap="inferno", stretch="log"), other_style=image.MapStyle(cmap="cividis")
)
```

每一步都返回新的 `ImageData`，操作记录在 `.ops` 里（所以 `repr` 会显示操作链）；
自由函数（`gaussian_smooth`、`compose_maps` 等）仍然可用于普通数组。
`cmap="sauron"` 是 Cappellari & Emsellem 的 SAURON/ATLAS³D 速度图（零值处为
绿色）；stitching 背后的 mask 也暴露出来
（`mask1, mask2 = gas.process.compose.masks()`）。Adaptive binning 需要可选的
`powerbin`（`pip install pynbodyext[image]`）；其余只需要 `numpy`、`scipy` 和
`matplotlib`。

---
