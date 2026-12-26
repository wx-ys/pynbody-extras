# pynbodyext · 星系模拟分析与可视化

[English](README.md) · [安装](#安装) · [快速开始](#快速开始) · [专题指南](docs/README.zh-CN.md) · [仓库地图](#仓库地图)

用 [pynbody](https://github.com/pynbody/pynbody) 快照测量星系性质、生成径向剖面、制作模拟观测图。
可以让多项测量共用同一批粒子，保存带版本的结果，再跨快照比较。

## 安装

建议在新建的 **Python 3.11 或更高版本**虚拟环境中安装。核心包会安装 pynbody 2.8.0 或更高版本。
[第一个分析示例](examples/first_analysis.py)无需下载模拟数据。若 Windows 使用旧代码页，
请先在 PowerShell 中运行 `$env:PYTHONUTF8 = "1"`。

```bash
git clone https://github.com/wx-ys/pynbody-extras.git
cd pynbody-extras
python -m pip install -e .
python examples/first_analysis.py
```

示例测得 30 kpc 内的恒星质量为 **100 M☉**，半质量半径为 **1 kpc**，
并核验主轴、投影质量和配方重放结果。

| 需要的功能 | 在仓库根目录运行 |
| --- | --- |
| 测量、剖面和成像 | `python -m pip install -e .` |
| 自适应分箱与更多色图 | `python -m pip install -e ".[image]"` |
| SQLite 与 ORM | `python -m pip install -e ".[store]"` |
| PostgreSQL 与 psycopg 3 | `python -m pip install -e ".[postgres]"` |
| 可选的 [GPU 预览效果](docs/preview_effects.zh-CN.md) | `python -m pip install -e ".[gpu]"` |

若要安装带图像工具的完整发行包，请同时指定两个本地项目。

```bash
python -m pip install -e . -e "./packages/pynbodyext[image]"
```

两种发行包都用 `pynbodyext` 导入。根目录的 `pynbodyext-core` 提供代码，
完整包 `pynbodyext` 引入 SQLAlchemy 并锁定同版本核心包。
从[旧的单发行包迁移](docs/design/installation-matrix.md#supported-source-installation-and-migration)时，先卸载旧包再安装新组合，以免删除共用文件。

[原生扩展](cpp/README.zh-CN.md)需要 C++17 编译器。缺少扩展时无法使用引力求解器和
`vcirc` 等盘面旋转计算。OpenMP 可选。macOS 上可运行 `brew install libomp`，
自定义安装路径可设置 `LIBOMP_PREFIX`。构建前设置 `PYNBODYEXT_OPENMP=0` 可禁用 OpenMP。

## 快速开始

### 第一次分箱

依次运行以下 Python 代码。先在内存中创建三颗恒星，前两颗落在同一个 x 区间，合计质量为 4 M☉。

```python
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D

sim = pynbody.new(star=3)
sim["pos"] = SimArray([[0.2, 0, 0], [0.8, 0, 0], [1.5, 0, 0]], "kpc")
sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")

axis = Bin1D("x", edges=[0, 1, 2])
bins = axis(sim)
assert bins["mass.sum"].tolist() == [4.0, 5.0]
columns = bins.query("count", "mass.mean")
assert columns["count"].tolist() == [2, 1]
assert columns["mass.mean"].tolist() == [2.0, 5.0]
```

`axis["mass.sum"]` 创建可在其他快照上运行的配方，`bins["mass.sum"]` 读取已经测量的列。
一次取多列可用 `bins.query`。

### 测量恒星质量与半质量半径

如果使用真实数据，请先确定星系中心并处理周期边界。以下两项测量共用 30 kpc 球内的恒星选区。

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

这三颗恒星总质量为 **9 M☉**，前两颗只有 4 M☉，累积质量首次达到一半的位置是 **1.5 kpc**。
`inverted_cdf` 取这个采样半径，与 `r.icdf50@mass` 一致。
默认方法先扣除首个权重再插值，粒子质量不等时两者可能有明显差异。投影半径用 `cal_key="rxy"`。

用 `job(sim)` 直接取值，或用 `job.run(sim)` 获取带诊断信息的结果。
如果孔径由某一族粒子决定，请参考[嵌套选区](pynbodyext/filters/README.zh-CN.md)。
将[可逆变换](pynbodyext/transforms/README.zh-CN.md)绑定到流水线，退出时会恢复原坐标系。
单独执行带变换的属性计算时，成功后变换可能仍然生效。

### 图像后处理与可视化

用 `@` 组合两条轴，测量每个像素内的质量。图像行对应 y，列对应 x。

```python
from pynbodyext import viz

grid = axis @ Bin1D("y", edges=[-1, 1])
mass_map = grid["mass.sum"]
image = viz.image(mass_map(sim))
assert image.data.shape == (1, 2)
print(image.data)
```

接下来可以尝试[径向剖面、SPH 和图像处理](docs/particle_recipes.zh-CN.md#径向剖面与二维分箱)、
[交互相机](docs/interactive_observations.zh-CN.md)或[多面板绘图](docs/observation_panels.zh-CN.md)。

### 查找测量方法

[随包工具目录](docs/agent/disclosure.zh-CN.md)离线提供工具 ID 和英文摘要。
先用英文关键词筛选，再查函数签名或用 `section="Notes"` 读取指定小节。

```python
from pynbodyext import disclose

tools = disclose(kind="calculator", query="half-mass radius")
print(tools["calculator/ParamContain"])
print(disclose("calculator/ParamContain", level=2)["signature"])
```

## 更多示例

### 球壳流率与粒子 ID

[测量穿过球壳的气体外流，并匹配重复查询的粒子 ID](docs/particle_recipes.zh-CN.md#球壳流率与粒子-id)。
球壳包含内边界，排除外边界，流入为负。

### 星系结构与演化

[测量星系主轴、Gini 和 M20](docs/particle_recipes.zh-CN.md#星系结构与演化)，
或[按红移比较两条演化轨迹](docs/database.zh-CN.md#按红移比较两条时间轴)。

### 保存与复用结果

安装 `store` 扩展或完整发行包后，运行 `python examples/save_results.py`。
示例创建临时快照和 SQLite 数据库，保存并刷新结果，再打开之前固定的版本。
详见[数据库模式与样本研究](docs/database.zh-CN.md)。

## 仓库地图

| 目标 | 入口 |
| --- | --- |
| 选择分析方法 | [专题指南](docs/README.zh-CN.md) · [可运行示例](examples/README.zh-CN.md) · [分析规划](docs/agent/README.zh-CN.md) |
| 查找或添加测量 | [包导航](pynbodyext/README.zh-CN.md) · [物理量索引](pynbodyext/properties/README.zh-CN.md) · [扩展开发](pynbodyext/extensions/README.zh-CN.md) |
| 制作图像与图表 | [数值成像](pynbodyext/imaging/README.zh-CN.md) · [场景与观测](pynbodyext/viz/README.zh-CN.md) · [配色](docs/plot_colors.zh-CN.md) |
| 核对兼容性 | [导入路径迁移](docs/adr/0032-flat-packages-and-sql-backends.md) · [输入与历史结果的支持范围](docs/adr/0068-scientific-inputs.zh-CN.md#支持范围) · [契约](CONTEXT.zh-CN.md) · [设计决策](docs/design/README.zh-CN.md) |
| 参与开发 | [流程](AGENTS.zh-CN.md) · [测试](tests/README.zh-CN.md) · [基准](benchmarks/README.zh-CN.md) · [脚本](scripts/README.zh-CN.md) |
| 追踪变更 | [待办任务](docs/work/INDEX.md) · [月度归档](docs/history/README.zh-CN.md) |

### 开发环境

在仓库根目录用 [uv](https://docs.astral.sh/uv/) 安装工作区全部可选依赖，并运行快速测试。

```sh
uv sync --frozen --all-packages --all-extras
uv run --no-sync python -m pytest -m "not data and not slow"
```

若只需核心包，可在独立的工作副本中运行 `uv sync --locked --package pynbodyext-core --no-default-groups`。
在 Linux 和 macOS 上，`make setup` 还会安装指定版本的 Python 和 Git 钩子。
`make check` 执行开发检查。`make test-all` 包含真实数据测试，首次运行可能下载约 1.1 GB 数据。
版本同步与打包见[发行包契约](CONTEXT.zh-CN.md)。
