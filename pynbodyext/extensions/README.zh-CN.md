# 新增科学计算

[English](README.md) · [维护说明](AGENTS.zh-CN.md) · [包导航](../README.zh-CN.md)

根据接收数据的接口选择目录。直接在该目录下新增一个公开 Python 文件，新进程首次请求这类计算时就会发现它。一个文件可声明多项计算。私有辅助文件用下划线开头。无需维护集中导入列表，也无需指定科学领域。

| 目录 | 声明 | 调用示例 |
| --- | --- | --- |
| [bin_derived](bin_derived/) | `@derived`, `@query_factory` | `grid[key]`, `plan.queries` |
| [profile_posts](profile_posts/) | `ProfilePost` | `grid.profile.post` |
| [image_posts](image_posts/) | `ImagePost`, `ImageTransform` | `image.post` |
| [volume_posts](volume_posts/) | `VolumePost`, `VolumeTransform` | `volume.post` |
| [field_posts](field_posts/) | `Post`, `family = "field"` | `field.covering_fraction` |
| [posts](posts/) | `Post` | `Post.available()`, `op.apply(value)` |
| [properties](properties/) | `PropertyBase` | `from pynbodyext.properties import MyMeasurement` |
| [postprocessors](postprocessors/) | `PostprocessorBase` | `from pynbodyext.properties import MyReduction` |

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

装饰器声明带版本的列。可选的工厂为计划和实测网格同时提供快捷方法。用 `requires` 声明读取的列。只有原有的多列实现需要成组注册函数。统计、轴属性和查询语法仍归 [bins](../calculate/bins/README.zh-CN.md) 管理。

## 其他接口

- 参考[普通值操作](posts/ppv.py)或[剖面操作](profile_posts/bars.py)。用冻结的数据类声明设置，提供操作名和正整数版本。剖面声明所需列后，可以使用保存的数据，无需导入生成这些列的代码。
- [InertiaTensor](properties/inertia.py) 负责测量，[PrincipalAxes](postprocessors/inertia.py) 独立处理测量结果，后者通过 `source=` 绑定数据源。可重放计算器应明确声明稳定的 `signature_name`。未声明持久名称的本地类沿用原有重放规则。
- 通过 `ImagePost.available()` 和 `VolumePost.available()` 分别列出操作。用 `Post.qualified()` 同时查看 `image.smooth` 和 `volume.smooth`。无参数的 `Post.available()` 保留原有的短名称视图。

仅发现随包发布的受信任代码。若模块导入失败或名称冲突，按报错定位源文件，修复后重启。运行中的进程不会重复扫描。已安装发行包的用户需要安装包含新文件的版本。[发布检查](AGENTS.zh-CN.md) 会重新生成静态补全和离线目录。
