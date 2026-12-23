# 按分析目标和可用数据选择测量路径

[English](matrices.md) · [查询指南](disclosure.zh-CN.md) · [五级行动](actions.zh-CN.md) · [科学工作流](workflows.zh-CN.md)

68 个分支均提供 `matrix` 路径。原分支概览保留代表性入口。先明确科学目标，再判断该入口是否匹配。沿返回的路径继续查询，包括共用的[恒星棒路径](bars.zh-CN.md)。

## 比较输入

```python
from pynbodyext import disclose

branch = "measure/projection/ppv"
matrix = disclose(branch)["matrix"]
goals = disclose(matrix)["children"]
choices = disclose(branch, goal="spectrum")["children"]
available = disclose(branch, source="particles")["children"]

direct = disclose(branch, goal="spectrum", source="cube")
build = disclose(branch, goal="spectrum", source="particles")
assert direct["details"]["action"] == "measure"
assert build["details"]["action"] == "compose"
assert build["details"]["via"] == ["pynbodyext.properties.PPVCube"]
assert build["details"]["entry"] == direct["details"]["entry"]
wiring = disclose(build["path"], section="Composition", lang="zh-CN")
```

已有的位置–位置–速度立方体包含各速度道的权重。只有粒子时先构造立方体。`cube_plan` 路径则把操作绑定到尚未执行的计算器。三条路径都面向积分光谱，但输入条件不同。仅按输入筛选时，返回可选目标，由调用方确定科学问题。用 `next_offset` 继续翻页。

`details.requires` 列出必要输入标识，`checks` 说明待核实的科学前提，`scope` 说明适用范围及限制。`via` 按顺序列出上游组件。部分组件分别提供不同的参数，按 `how` 说明衔接。`entry` 是最终操作。每个组件都可独立查询签名和文档。

在选定路径上，`Inputs` 汇总起始输入和待核实条件，`Parameters` 在有参数时说明最终操作的参数，`Output` 描述返回值或逐次产出的数据块。API 示例演示操作用法，参数选项可能与所选路径不同。

## 声明证据

```python
from pynbodyext import disclose

family = "measure/gas/flows"
route = disclose(family, goal="shell_flux", source="particles", lang="zh-CN")
path = route["path"]
inputs = ["pos", "mass", "rmin", "rmax"]
partial = disclose(path, fields=inputs)
assert partial["assessment"]["missing"] == ["vel"]
assert "frame" in partial["assessment"]["unknown"]
with_velocity = disclose(path, fields=inputs + ["vel"], checks={"frame": False})
assert with_velocity["assessment"]["failed"] == ["frame"]
criteria = route["details"]["checks"]
definition = disclose(path, section="Definition")["content"]
```

用 `fields` 声明当前路径已具备的输入。按 `requires` 的标识列出粒子字段、半径等参数、已测产品或逻辑输入，区分大小写。清单未知时省略 `fields`，明确都没有时才传 `[]`。`checks` 是检查项名称到布尔值的映射。逐条独立核实单位、参考系、样本等条件。字段存在不能证明这些前提成立。

| 状态 | 如何理解 |
| --- | --- |
| `choose` | 比较科学目标或输入，包括同一物理量的多条路径。 |
| `verify` | `unknown` 列出尚未报告的信息，先核实。 |
| `blocked` | `missing` 列出缺失输入，`failed` 列出未通过的检查。若输入类型不适用，`missing` 包含 `source`，可比较返回的其他选项。 |
| `ready` | 声明满足列出的前提，仍需自行核实真实数据和结果。 |
| `unlisted` | 没有收录该目标标识。先检查拼写、搜索其他分支，再判断能力是否缺失。 |

例如，确认已有的立方体符合布局要求之后，再查询操作和示例。

```python
from pynbodyext import disclose

case = disclose("measure/projection/ppv", goal="spectrum", source="cube")
checked = disclose(case["path"], fields=["cube"], checks={"layout": True})
assert checked["assessment"]["status"] == "ready"
api = disclose(checked["details"]["entry"])
example = disclose(checked["path"], section="Example")["content"]
```

读取器不检查快照、验证数组或执行示例。声明证据时查询概览，正文按节另取。概览和科学前提提供双语版本。API 正文会返回实际语言，通常为英文。

在选择矩阵中用 `disclose(matrix, section="Extension", lang="zh-CN")` 可直接读取以下判断依据。

## 扩展判断

1. 先处理输入缺失、前置条件未满足或定义有歧义的情形。已有柱密度图无法恢复测量球壳流率需要的逐粒子速度。应获取缺失数据，或在科学定义允许时另选方法。
2. 比较定义和单位。已有合适的专用测量时停在 `measure`。若差异在选区、聚合或处理顺序，查看 `compose` 和上游引用。核对几何、权重、坐标与留存字段是否匹配。
3. 已有输出保留了所需信息，但缺少目标变换时，查看 `derive`、`registry/derived` 和 `registry/posts`。例如，可以把已存 PPV 速度道上的自定义统计写成后处理器。
4. 物理定义需要已有结果未保留的粒子信息时，先确认能拿到原粒子及所需字段，再查看 `calculator`。建立参考计算并测试边界情况。
5. 只有明确性能目标、实测瓶颈和已验证的参考实现都具备时，才考虑 `native`。具体决定由外部调用方作出。

## 维护矩阵

在 `docs/agent/matrices/` 对应专题文件中维护分支、目标标识、双语标题和可用输入选项。双语文本按英文、中文顺序配对。每个来源给出分支内的操作入口、必要输入标识、可核实的前提条件及科学适用范围。组合路径同时提供 `via` 和 `how`。短名称在 `pynbodyext.properties` 下解析，其他入口用完整公开名称。恒星棒试点继续使用 `bars.json` 和已注册的列依赖。重新生成[发布资源](disclosure.zh-CN.md)并运行矩阵测试。矩阵只列出经过核对的组合，未穷举任意插件操作。
