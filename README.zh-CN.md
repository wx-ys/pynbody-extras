# pynbodyext：pynbody 的扩展与工具

[English](README.md) | [简体中文](README.zh-CN.md)

`pynbodyext` 通过可组合的 calculator、分箱 profile 和可直接发布的二维图来扩展
[pynbody](https://github.com/pynbody/pynbody)。
通过 `pynbodyext.viz` 统一使用[模拟场景、相机观测和大数组](pynbodyext/viz/README.zh-CN.md)。
获取数组见[数值成像](pynbodyext/imaging/README.zh-CN.md)，对比多图、分组色条和局部放大见
[Matplotlib 面板](docs/observation_panels.zh-CN.md)。
无需快照即可[旋转合成星系盘并回放速度图](docs/interactive_observations.zh-CN.md)。

**注意：项目仍在积极开发中，欢迎反馈和贡献！**

[代码导航](pynbodyext/README.zh-CN.md) · [导入路径迁移](docs/adr/0032-flat-packages-and-sql-backends.md) · [SQLite 与 PostgreSQL](docs/database.zh-CN.md#选择后端)

## 仓库地图

| 目标 | 文件与目录 |
| --- | --- |
| 开始分析 | [快速开始](#快速开始)、[可运行示例](examples/README.zh-CN.md)、[科学分析指南](docs/README.zh-CN.md) |
| 用智能体规划分析 | [`pynbodyext.disclose()`](docs/agent/disclosure.zh-CN.md)、[任务导航](docs/agent/README.zh-CN.md)、[恒星棒分析](docs/agent/bars.zh-CN.md)、[API 审计](docs/agent/audit.zh-CN.md) |
| 查找物理量或扩展功能 | [Python 包](pynbodyext/README.zh-CN.md)、[按主题查找测量](pynbodyext/properties/README.zh-CN.md)、[C++ 内核](cpp/README.zh-CN.md) |
| 理解设计 | [术语与契约](CONTEXT.zh-CN.md)、[架构](docs/design/architecture.zh-CN.md)、[决策记录](docs/adr/) |
| 修改和验证代码 | [维护指南](AGENTS.zh-CN.md)、[测试](tests/README.zh-CN.md)、[性能测量](benchmarks/README.zh-CN.md)、[维护脚本](scripts/README.zh-CN.md) |
| 构建发行包 | [核心包元数据](pyproject.toml)、[原生构建](setup.py)、[完整安装元数据](packages/pynbodyext/pyproject.toml) |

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
[使用指南](docs/database.zh-CN.md) · [可运行示例](examples/save_results.py)。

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
Python 导入路径仍为 `pynbodyext.*`。两者都提供 image、store、postgres、dev、bench、gpu extras。
gpu 增加 wgpu，用于[可选显示效果](docs/preview_effects.zh-CN.md)。
postgres 增加 SQLAlchemy 和 psycopg 3。
image 增加 powerbin 和提供 [yt 色图](docs/plot_colors.zh-CN.md)的 cmyt，core 的 store 增加 SQLAlchemy。现有完整环境安装 core 不会自动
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
架构词汇和测试所约束的不变量在 [`CONTEXT.zh-CN.md`](CONTEXT.zh-CN.md)。
工作项和跨设备交接在 [文档与交接](docs/README.zh-CN.md)；
当前队列在 [`docs/work/INDEX.md`](docs/work/INDEX.md)。

---

## 快速开始

### 第一次分箱

只需安装核心包，即可在内存中创建三颗恒星并完成测量。前两颗位于同一个箱内，质量之和为 4。

```python
import pynbody
from pynbodyext.calculate import Bin1D

sample = pynbody.new(star=3)
sample["x"] = [0.2, 0.8, 1.5]
sample["mass"] = [1.0, 3.0, 5.0]

axis = Bin1D("x", edges=[0, 1, 2])
bins = axis(sample)
assert bins["mass.sum"].tolist() == [4.0, 5.0]
columns = bins.query("count", "mass.mean")
assert columns["count"].tolist() == [2, 1]
assert columns["mass.mean"].tolist() == [2.0, 5.0]
```

用 `bins["mass.sum"]` 读取单列，用 `bins.query(*keys)` 一次计算多列。
若要在多个快照上重复测量，先保存配方 `total = axis["mass.sum"]`，再调用
`total(sample)`。接下来可以阅读[分箱查询指南](pynbodyext/calculate/bins/README.zh-CN.md)
或[注册自定义测量](pynbodyext/calculate/bins/README.zh-CN.md#增加一个量或后处理)。

### Calculator

假设已加载的快照 `sim` 已处理周期边界并定好中心。要计算 30 kpc 球内的恒星质量和三维半质量半径，
把选区放在外层，让两个测量使用同一批粒子。没有快照时可直接运行
[完整示例](examples/first_analysis.py)，它还会计算主轴、生成二维质量图并重放配方。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamContain, ParamSum

stars = FamilyFilter("star") & Sphere("30 kpc")
mass = ParamSum("mass")
r50 = ParamContain(0.5, method="inverted_cdf")
job = Pipeline({"mass": mass, "r50": r50}).filter(stars)
result = job.run(sim)
print(result.value["mass"].in_units("Msol"), result.value["r50"].in_units("kpc"))
```

只要总质量时用 `mass.filter(stars)(sim)`。用 `job(sim)` 直接取多项结果，
用 `job.run(sim)` 获取带执行树和诊断的 Result。`job.dependency_tree` 可在执行前查看依赖。
算术表达式如 `2 * r50` 仍是可以组合的配方。

- **半径定义**　`inverted_cdf` 取累计质量首次达到一半的采样半径，与 `r.icdf50@mass` 一致。
  投影半径用 `cal_key="rxy"`。默认 `ParamContain(0.5)` 保留扣除首粒子权重后的历史插值，
  中心粒子很重或同半径粒子不等重时，两者可能明显不同。
- **动态孔径**　连续两次 `.filter()` 表示同一输入上的交集。
  若要先从恒星求半径，再选孔径内粒子，使用 `sim.star` 或[嵌套选区](pynbodyext/filters/README.zh-CN.md)。
- **临时坐标系**　将可逆变换绑定到 [Pipeline](pynbodyext/transforms/README.zh-CN.md)，离开时会恢复。
  单独运行带变换的属性成功后会保留变换，即使使用默认 `revert=True`。需要在临时参考系中保存分箱结果时，
  在退出作用域前用 `axis.select(*keys)` 取列。
- **复用和扩展**　修改参数请新建配方。按任务查看[物理量](pynbodyext/properties/README.zh-CN.md)、
  [分箱与插件](pynbodyext/calculate/bins/README.zh-CN.md)和[跨对象研究](docs/database.zh-CN.md)。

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

[科学分析指南](docs/README.zh-CN.md#按分析问题查找示例)收录气体输运、恒星反馈、盘动力学、
观测量、星系样本与大规模模拟的示例。[测量索引](pynbodyext/properties/README.zh-CN.md)
列出每种物理量的公开接口和源文件。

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
from pynbodyext.imaging.image import ImageData

image = ImageData(np.array([[1, 0], [0, 3]]))
segment = np.ones(image.shape, dtype=bool)
stats = image.process.morphology
print(stats.gini(mask=segment), stats.m20(mask=segment))  # 0.83333, -0.60206
```

掩码为 True 且数值有限的像素参与测量。Gini 使用通量绝对值，至少需要两个像素。
M20 要求通量非负，使用单位相容的像素中心坐标计算二阶矩。
从最亮像素开始按整像素累加，达到总通量的 20% 时纳入所有同亮度像素。
总通量为零时无法测量，总二阶矩为零时 M20 无定义。

运行[四粒子示例](examples/compare_galaxies.py)，可以[按红移比较两条时间轴](docs/database.zh-CN.md#按红移比较两条时间轴)、
设置每批粒子数预算并绘制 SubLink 并合树。

### Profile

用 `Bin1D` 测量剖面，用 `@` 组合多根轴生成地图。粒子统计写作
`字段[.变换...].统计量[@权重]`。例如，`vz.abs.mean@mass` 表示每个箱内
|vz| 的质量加权平均值。已注册的量可以直接按名称读取，例如 `count`。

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

用 `profile.stat.keys()` 查看统计量名称示例，用
`profile.queries.describe("vz.disp@mass")` 检查查询定义。
加权求和的单位是字段单位乘以权重单位。均值和弥散保留变换后的字段单位，
方差的单位为其平方，偏度无量纲。对照粒子和相机测量前，请先了解
[分位数约定](pynbodyext/calculate/bins/README.zh-CN.md#比较加权分布)。
一维 `enclosed_mass` 累积时，空壳贡献为零，空壳自身的 `mass.sum` 仍为 NaN。
有粒子的壳层若含无效质量，异常值会继续传播。

变换先作用于每个粒子的数值。`abs` 保留单位，`square` 和 `sqrt` 沿用 pynbody 的单位运算。
`log` 和 `log10` 以当前输入单位的一个单位量为基准，结果无量纲。跨快照比较对数时，
应先将输入字段换算到相同单位。

要用粒子的核函数平滑稀疏地图，可以对 `sph_render` 使用相同的查询。

```python
bins2d.sph_render["mass.sum"]         # 每个 cell 的质量，kernel 平滑，单位相同
bins2d.s.sph_render["count"]          # 只取恒星；是分数——这是 kernel count
bins2d.sph_render["vz.abs.mean@mass"] # 先变换 |vz|，再做质量加权平均
bins2d.sph_render["vz.median"]        # 分位数：kernel 触及的每个粒子
bins2d.sph_render["mass.sum.density"] # 派生密度，先平滑再求比值
bins2d.sph_render["gas_fraction"]     # 声明 allow_sph=True 的派生属性
```

使用两个或三个不同的空间轴，各轴等间距。默认在网格中心采样核函数。
用 `bins2d.sph_render.query("vz.mean@mass", "vz.disp@mass")` 批量计算可复用邻居。
为了和历史结果对照，可显式选择 `bins2d.sph_render(sampling="pynbody")`，
按 pynbody 的像素分配方式计算计数、求和、均值和均方根。

每个粒子都需要平滑长度。多个粒子族没有统一的平滑长度字段时，
可用 `bins2d.sph_render(smooth="kdtree")`。同一视图还可配置
`kernel`、`smooth_floor` 和 `wrap`。分箱结果会缓存不同配置的视图及其测量结果。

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
通过 `mask1, mask2 = gas.process.compose.masks()` 可以取得拼接用的两张掩膜。

用 `image.cmaps.ColorScheme` [统一配色并查询来源](docs/plot_colors.zh-CN.md)。
密度图可用 `arepo_cubehelix`，速度图可用 Cappellari 与 Emsellem 设计的
`sauron` 并设置对称范围，完整周期的角度可用 `twilight_shifted`。
自适应分箱和 `cmyt.*` 色图需要安装 `image` 可选依赖。

---
