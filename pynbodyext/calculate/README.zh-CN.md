# 计算器与执行图

[English](README.md) · [包导航](../README.zh-CN.md) · [样本补缺](REFERENCE.zh-CN.md) · [完整英文参考](REFERENCE.md) · [维护指引](AGENTS.zh-CN.md)

从 `pynbodyext.calculate` 导入节点基类和 `Pipeline`。给定已加载的快照
`sim`，下面的自定义节点按指定字段求和。两个输出共用同一个质量测量。

```python
from pynbodyext.calculate import Pipeline, PropertyBase

@PropertyBase.dataclass
class Total(PropertyBase):
    field: str

    def calculate(self, sim, params=None):
        return sim[self.field].sum()

mass = Total("mass")
measure = Pipeline({"total": mass, "half": mass / 2})
print(measure.dependency_tree)
result = measure.run(sim)
print(result.value, result.execution_tree)
```

用 `result.get("total")` 读取命名结果。要查看计算过程，可以直接查询已有的依赖图。
下面的列表中，每个共享依赖只出现一次。

```python
nodes = result.find("descendants", relative_to=result.root)
for node in nodes:
    print(node.label, node.status, result.observations.of(node))
```

节点没有观测记录时，`of` 返回 `None`。要沿每条路径查看节点，可以从
[calculate.result](result/) 导入 `ResultQuery`，调用
`ResultQuery.walk_depth_first(result)`。它从根节点开始，在每个父节点下分别访问共享子节点。

| 目的 | 从这里开始 |
| --- | --- |
| 为测量选择粒子或参考系 | [筛选](../filters/README.zh-CN.md)、[变换](../transforms/README.zh-CN.md) |
| 新增测量或处理上游结果 | [物理量](../properties/README.zh-CN.md)中的 `PropertyBase` 与 `PostprocessorBase` 用例 |
| 查询分箱、拟合剖面、找棒或处理图像 | [入门与插件示例](bins/README.zh-CN.md)、[Bin1D 与 BinND](bins/nodes.py)、[ImageData](../imaging/README.zh-CN.md) |
| 查明依赖求值顺序、缓存命中或异常 | [运行时](runtime/README.zh-CN.md) |
| 重用单个结果或按版本回读 | [ResultStore](store/README.zh-CN.md) |
| 比较多个对象和测量 | [SampleTable](sample.py) 或 [StudyTable](study/table.py) |

## 在笔记本中查看配方和结果

富文本卡片先显示非默认输入和作用域。展开 **Overview** 可查看缓存策略与依赖数，
**Parameters** 列出全部参数并标出默认值，**Signature** 给出表达式和完整哈希。
`not reconstructible` 提醒你仅凭签名无法重建这份配方。
嵌套变换链按声明顺序展示每一步。依赖树保留原分组，直接子节点数可以与步骤数不同。

结果卡片显示状态和数值预览，大数组显示形状、数据类型和可用单位。
展开 **Named values** 可查看各项输出。收集到的错误默认展开，点开相应节点的
**Traceback** 可查看回溯。计算时请用 `result.value` 或 `result.get("total")` 读取数据。
`from store` 表示本次结果来自存储。现场计算后保存的结果也会有版本号，
用 `result.store_ref` 可以定位对应版本。

大图默认切换到 **summary** 摘要。**on demand** 一行列出可单独查看的报告。
在新单元格中输入所需的属性，如 `calc.dependency_tree`、`result.execution_tree`、
`result.performance` 或 `result.named_values`。查看配方表达式用
`calc.to_signature().pretty()`。这些操作读取已有对象，不会重新运行计算。
只看运行结果的前几层可用 `result.report_node_tree(max_depth=2, max_children=8)`。

摘要不会把各份报告的内容写入笔记本。若要离线查看完整详情，在临时设置内显示对象。

```python
from IPython.display import display as show
from pynbodyext.calculate import display

with display.repr_style("rich", details="full"):
    show(result)
```

`details="summary"` 让小图也只显示摘要。默认的 `"auto"` 会在格式化前预估展开规模。
完整显示深层或大量复用的配方仍可能很慢。摘要跳过签名检查，判断能否重建配方可查
`calc.to_signature().constructible`。

若要把笔记本发布到 GitHub，先执行 `from pynbodyext.calculate import display`，
再用 `with display.repr_style("simple"):` 切换到简洁模式。
该模式会列出可单独查看的报告属性，如 `result.execution_tree`。

## 向计算器传入值或配方

假设一个物理量声明了 `value: Param[object]`，并在 `calculate` 中读取
`params["value"]`。默认解析器会对直接传入的计算器或可调用对象求值，保留普通容器中的内容。

| 实参 | 物理量读取到的值 |
| --- | --- |
| 上例中的 `mass` | 测得的总质量 |
| `[mass]` | 包含计算器本身的列表 |
| `{"inputs": (mass, callback)}` | 嵌套的计算器和可调用对象，二者均未求值 |

依赖发现会遍历映射的值、列表和元组。配方签名也记录嵌套值，因此将容器中的质量计算换成温度计算
会改变签名。某个依赖出现在图中，并不意味着默认解析器会执行它。若操作需要逐项取得测量值，
其实现必须显式解析这些元素。详见[参数解析器](params/resolution.py)。

## 查找适用于已测值的操作

每个宿主在首次使用时发现自己的[科学操作](../extensions/README.zh-CN.md)。
例如，从像素数组创建图像后即可直接使用 `image.post`。

```python
from math import isclose
from pynbodyext.imaging.image import as_image

image = as_image([[1., 2.]])
assert isclose(image.post.gini(), 1 / 3)

from pynbodyext.calculate import Post
assert "covering_fraction" in Post.for_family("field")
```

用 `Post.qualified()` 查看完整清单，其中同时保留 `image.smooth` 和 `volume.smooth`。
`Post.available()` 为名称唯一的操作保留短名，重名时分别列出带所属组的完整名称。
独立的粒子测量和单源后处理计算器从文档指定的模块显式导入。
对于包外定义的计算器或操作，在每个执行或回放配方的进程中都要导入其定义模块。

## 比较不同快照的质量

对已加载、带质量单位的快照，可以用 `SampleTable` 和同一个计算器逐个测量。
每次测量保留快照的原始单位。比较数值前先选定目标单位，同一列混有多种单位时必须显式指定。

```python
from pynbodyext.calculate import SampleTable
from pynbodyext.properties import ParamSum

sample = SampleTable({"M": ParamSum("mass")}).compute([sim])
masses = sample.column("M", units="Msol")
rows = sample.to_records(units={"M": "Msol"})
```

使用 pandas 时，给 `to_dataframe` 传入相同的单位映射即可。带掩膜的标量在样本数值列中
显示为 NaN，在记录中显示为 `None`。要固定结果版本、检查每个单元格的状态，可用
[数据库研究](../../docs/database.zh-CN.md)。即使计算成功，研究表的
`table.column("M", units="Msol")` 也会保留测量掩膜。实际测得的 NaN 仍不带掩膜。

用 `sample.missing()` 查找尚未测量或测量失败的单元格。`sample.fill_from_store()`
补缺时会保留成功返回的 `None` 及其原始回执。要重新计算整行，调用
`sample.add(sim, reuse=False)`。

含 `a` 或 `h` 的量请在各自快照仍可用时换算。离线表格保留单位，但可能缺少逐行换算所需的
宇宙学参数。要离线比较，请先把测量值换算到物理单位再保存。

使用 `take=` 只加载部分粒子时，根快照和视图的身份仅在本次会话有效。要跨会话复用结果，
请注册逻辑快照并绑定专用加载器，保证每次按相同顺序加载相同粒子。若旧版本把部分加载的
结果存到了完整文件的路径下，请对完整快照重新计算受影响的测量。使用 Database 时指定
`mode="refresh"`，使用结果存储时指定 `reuse=False`。

## 更改测量

更换字段、筛选器或其他参与签名的参数时，请新建计算器。例如，用
`SampleTable({"M": ParamSum("mass"), "X": ParamSum("x")})` 分别计算质量和 x 坐标的总和，
两列各自保留单位。原地修改计算器可能让不同测量沿用同一个旧键。
查询时会检查当前计算器及其嵌套依赖，即使缓存已命中也会拒绝这种改动。

要做历史比较，可以事先保存 `calc.to_signature()`，之后仍可用
`SignatureCatalog.add` 登记该签名，也可以读取此前固定版本的结果。
如果怀疑旧列或缓存结果的标识有误，请重新构建配方，在相同输入上重新测量。
[运行指南](runtime/README.zh-CN.md)介绍了强制刷新的方法。

签名保存只读快照，嵌套的列表和字典也受保护。需要检查、编辑或导出记录时，
用 `as_dict()` 取得独立副本。

```python
from pynbodyext.calculate import CalculatorSignature
from pynbodyext.properties import ParamSum

original = ParamSum("mass").to_signature()
record = original.as_dict(full=True)
restored = CalculatorSignature.from_dict(record)
assert restored.same_identity(original)
```

编辑 `record` 不会改变这两份快照。变更定心孔径或坐标恢复策略时，
用 `measure_with(...)` 或 `revert(...)` 创建新变换，避免直接给已签名变换的字段赋值。
一次签名过程中，共享子表达式只编码一次，每个输出仍保留各自的诊断路径。
每次执行都会重新检查当前输入，批处理中的各次调用也一样。

## 从配方到结果

- [nodes](nodes/) 定义节点和组合规则。[params/fields.py](params/fields.py) 声明参数，[params/resolution.py](params/resolution.py) 解析依赖。
- [runtime/engine.py](runtime/engine.py) 执行依赖图。[diagnostics](diagnostics/) 收集耗时和跟踪信息，[result/result.py](result/result.py) 提供 `Result`。
- [result/signature.py](result/signature.py) 定义配方身份，[store/base.py](store/base.py) 负责结果版本。[display.py](display.py) 定义卡片与显示样式。
