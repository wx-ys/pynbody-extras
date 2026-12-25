# 新增科学计算

[English](README.md) · [维护说明](AGENTS.zh-CN.md) · [包导航](../README.zh-CN.md)

根据接收数据的接口选择目录。下表六种扩展都有宿主调用入口。直接新增一个公开 Python 文件，新进程首次请求该类扩展时会自动导入并注册。一个文件可以声明多项计算。私有辅助文件用下划线开头。无需指定科学领域。

| 目录 | 声明 | 调用示例 |
| --- | --- | --- |
| [bin_derived](bin_derived/) | `@derived`, `@query_factory` | `grid[key]`, `plan.queries` |
| [profile_posts](profile_posts/) | `ProfilePost` | `grid.profile.post` |
| [image_posts](image_posts/) | `ImagePost`, `ImageTransform` | `image.post` |
| [volume_posts](volume_posts/) | `VolumePost`, `VolumeTransform` | `volume.post` |
| [field_posts](field_posts/) | `Post`, `family = "field"` | `field.post` |
| [posts](posts/) | `Post` | `Post.for_family("value")`, `op.apply(value)` |

## 显式导入独立计算器

[粒子测量](properties/)继承 `PropertyBase`，[单源后处理](postprocessors/)继承 `PostprocessorBase`。从具体模块导入即可注册该模块的配方类型。两个目录都不扫描。[公开测量索引](../properties/README.zh-CN.md)列出可从 `pynbodyext.properties` 按需导入的名称。

```python
from pynbodyext.extensions.properties.inertia import InertiaTensor
from pynbodyext.extensions.postprocessors.inertia import PrincipalAxes

axes = PrincipalAxes(source=InertiaTensor())
```

## 共享代码放在哪里

接收数组、测量结果或已选粒子的数值函数放在[数值算法目录](../kernels/README.zh-CN.md)。例如，[剖面棒结构分析](profile_posts/bars.py)和[棒结构后处理](postprocessors/bars.py)各自准备输入，共用[棒结构检测函数](../kernels/bars.py)。

粒子归属和实时网格几何放在[分箱测量](../calculate/bins/_measurements/)，列标识和数据转换放在[适配器](../calculate/bins/_adapters/)。计算器共用的参数处理和数据源检查放在 [_shared](_shared/)。这些目录都不参与自动发现。

## 衍生列与可选快捷方法

只需新增下面的文件。随后开启新会话，使用位置单位为 kpc 的快照 `sim`。

```python
# pynbodyext/extensions/bin_derived/population.py
"""Flag occupied bins in a particle sample."""

from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.calculate.bins.extensions import BinQuery, derived
from pynbodyext.calculate.bins.science import query_factory


@derived(name="demo_populated", version=1, requires=("count",))
def populated(grid, *, minimum=1):
    """Flag bins containing at least the requested number of particles."""
    return grid["count"] >= minimum


@query_factory
def population(*, minimum: int = 1) -> BinQuery[BinsArray]:
    """Select bins by a minimum particle count."""
    return populated(minimum=minimum)
```

```python
from pynbodyext.calculate import Bin1D

x = Bin1D("x", edges=[0, 1, 2, 3])
grid = x(sim)
flags = grid["demo_populated"]
pairs = grid[x.queries.population(minimum=2)]
```

装饰器声明带版本的列。可选的工厂为计划和实测网格同时提供快捷方法。用 `requires` 声明读取的列。相关的多个列可以在模块内定义 `register()` 函数，由装配器调用一次。统计、轴属性和查询语法归 [bins](../calculate/bins/README.zh-CN.md) 管理。

## 其他接口

- 参考[普通值操作](posts/ppv.py)或[剖面操作](profile_posts/bars.py)。用冻结的数据类声明设置，提供操作名和正整数版本。剖面声明所需列后，可以使用保存的数据，无需导入生成这些列的代码。
- [InertiaTensor](properties/inertia.py) 负责测量，[PrincipalAxes](postprocessors/inertia.py) 独立处理测量结果，后者通过 `source=` 绑定数据源。可重放计算器应明确声明稳定的 `signature_name`。
- 通过 `ImagePost.available()` 和 `VolumePost.available()` 分别列出操作。用 `Post.qualified()` 同时查看 `image.smooth` 和 `volume.smooth`。`Post.available()` 只给不同组之间的重名操作加组名前缀。

仅发现随包发布的受信任代码。若模块导入失败或名称冲突，按报错定位源文件，修复后重启。运行中的进程不会重复扫描。已安装发行包的用户需要安装包含新文件的版本。[发布检查](AGENTS.zh-CN.md) 会重新生成静态补全和离线目录。

### 选择辅助函数的归属

仅本组使用的辅助函数放在组内带下划线的私有模块中。两个及以上扩展组共用的输入和参数约定放在 [_shared](_shared/)。先提取数值与单位，再进入数值内核。两类粒子测量入口通过 [ParticleInputs](../calculate/bins/_particle_inputs.py) 借用成员和几何，已存列仍由分箱适配器读取。

派生字段名必须是标识符。点号留给统计查询。使用 `Post.qualified()` 或 `Post.for_family()` 区分重名操作。体数据转换使用三维字段的 `.volume`。
