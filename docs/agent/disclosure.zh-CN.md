# 查询安装包内的分析目录

[English](disclosure.md) · [五级行动示例](actions.zh-CN.md) · [科学 API 契约](docstrings.zh-CN.md) · [ADR-060](../adr/0060-packaged-disclosure.zh-CN.md)

安装核心包后即可调用 `pynbodyext.disclose`。浏览时无需源码仓库或快照。外部 Agent 自行选取测量方法、决定编写和运行哪些代码。函数仅返回兼容 JSON 的数据，不运行示例，也不判断真实数据是否满足前提。

## 选择行动

```python
from pynbodyext import disclose

root = disclose()
actions = root["children"]
options = disclose("measure")
topics = disclose("measure/dynamics")
hits = disclose(query="stellar bar", limit=3)
```

从 `measure` 开始。定义不清或缺数据时，先澄清。根据 `advance_when` 决定是否进入 `next`，满足需求即可停止。

| 路径 | 判断依据 |
| --- | --- |
| `measure` | 现有专用测量是否符合物理定义、参考系和可用字段？ |
| `compose` | 能否组合已有的筛选、变换、测量和测量结果？ |
| `derive` | 注册分箱派生字段或对已有值进行后处理，能否补上所需变换？ |
| `calculator` | 实现定义是否必须直接读取粒子？ |
| `native` | 正确实现是否未达到具体性能目标，且性能剖析已定位到某个计算核？ |

用 `disclose("derive", section="Example")["content"]` 单独查看一个步骤。每级都有在同一个恒星盘上独立验证的示例。上表描述实现选择的顺序。[ADR-059](../adr/0059-progressive-disclosure.zh-CN.md) 描述每个选择需要读取的细节深度。

## 按阶段选择信息

安装包只提供英文内容。模式版本 2 将默认概览改为 L1。确定路径后可以直接读取某一级，
数字、L 标签和名称等效。上面的五种行动和披露深度彼此独立。

| 层级 | 名称 | 用途 |
| --- | --- | --- |
| L0 | `names` | 核对名称和角色。 |
| L1 | `summary` | 默认显示一句话摘要和导航。 |
| L2 | `contract` | 查看签名、输入、输出及错误。具体路径还给出前提、步骤和评估。 |
| L3 | `science` | 查看已有的定义、公式、适用范围、警告和参考文献。 |
| L4 | `examples` | 查看组合方法、相关操作和使用示例。 |
| L5 | `implementation` | 定位实现，查看算法说明和[按角色划分的扩展指南](implementation.zh-CN.md)。 |

```python
from pynbodyext import disclose

page = disclose("api")                                  # 12 names, roles and summaries
public = disclose("api", compact=True, limit=None)
print(len(public))
all_tools = disclose("api", role="all", compact=True, limit=None)
gas = disclose("measure/gas", listing=True)
flux = disclose("measure/gas/flows", compact=True)
derived = disclose("registry/derived", compact=True)      # registration paths as keys
measurements = disclose("pynbodyext.properties", role="measurement", compact=True)
methods = disclose("pynbodyext.properties.FourierModes", role="method", compact=True)
name = "pynbodyext.properties.RadialMassFlux"
assert flux[name] == public[name] == disclose(name)["summary"]
```

API 清单默认选择公开的类和函数。`class` 包括各种角色的类。可以选择 `function`、
`postprocessor` 等角色，或用 `method`、`property`、`member` 限定成员。
`all` 另含经审计的成员定义，继承的同一定义只计一次。
`listing=True` 将分支展开为清单，按角色过滤和紧凑模式也会自动进入清单。
紧凑字典把完整名称映射到 L1 摘要或 L0 角色。每个键都能作为路径回查。
导入前查看 `Aliases`，没有公开别名的定义不保证是公开接口。
审计还记录了清单以外的模块、常量和内部候选项。

列表默认每页 12 条，普通列表按 `offset=next_offset` 翻页，紧凑字典按设定页长递增 `offset`。
导出全部结果时传 `limit=None`，其他页长为 1 到 100 条。文本默认每页 4,000 字符，
用 `start=next_start` 继续，`max_chars` 最大为 16,000。字符上限只适用于 `content`，
元数据和结构化字段单独返回。

## 不知道名称时查找测量

```python
from pynbodyext import disclose

hits = disclose(query="net mass outflow shell", routes=True, limit=3)
task = "measure/gas/flows"
goals = disclose(disclose(task)["matrix"])["children"]
choice = disclose(task, goal="shell_flux", source="particles")
path = choice["path"]
contract = disclose(path, level=2)
blocked = disclose(path, fields=["pos", "mass", "rmin", "rmax"])
assert blocked["assessment"]["missing"] == ["vel"]
entry = contract["details"]["entry"]
parameters = disclose(entry, level="contract")
definition = disclose(path, level="L3")
composition = disclose(path, level=4)
extension = disclose(entry, level=5)
output = disclose(path, section="Output")["content"]
workflow = disclose("measure/gas", section="Workflow")["content"]
```

可先试 `disclose(query="恒星半质量半径", routes=True, limit=3)`，再用候选条目的
`level=2` 查看前提，选择估计方法。路径搜索支持少量中文术语，结果仍为英文。

| 物理问题 | 英文检索词 | 入口与首要选择 |
| --- | --- | --- |
| 恒星半质量半径 | half mass radius | 用 `ParamContain`，与总质量共用选区，指定三维或投影半径和分位数算法。 |
| 旋转支撑 | rotation support | 用 `KappaRot` 求能量总和之比。先确定中心、速度零点和旋转轴。 |
| 气体质量流率 | gas mass flux | 用 `RadialMassFlux` 测量球壳流率。核对符号约定和壳层厚度。 |
| SPH 相机 | SPH camera | 用 `viz.scene(gas).sph()` 沿有限射线积分平滑核。指定相机和平滑长度。 |

用简短英文和 `routes=True` 根据物理量、数据类型和前提查找候选路径。
普通 `query` 搜索名称、摘要和关键词。两种搜索都可用路径限定范围。
搜索无结果时换词或浏览[矩阵](matrices.zh-CN.md)。选定精确目标和来源后再声明输入。
省略路径时，唯一匹配会打开对应路径，多项匹配需继续选择。`fields` 和 `checks` 隐含 L2。
即使返回 `ready` 也要独立核实单位、样本和参考系。L2 的 `details.requires` 给出起始输入，
`details.checks` 给出条件，`details.via` 列出前序操作，`details.entry` 给出最终操作。
打开对应 API 可查看自身参数。

用 `section` 单独读取标题，与 `level` 和输入证据分开查询。标题不区分大小写时要求唯一匹配。
L2 给出成员已有的 `annotations`，这些字符串不会被求值。行动节点的 `details.entry` 是示例 API，
可单独打开以查看签名。版本信息记录在 L0 和 L1 的概览与普通清单中。可按目录读取 `Inputs`、`Output`、
`Definition`、`Composition` 或 `Example`，链接小节标出 `entry` 和 `source_section`。
可以参阅[七个专题示例](workflows.zh-CN.md)，或用 `disclose("examples/stellar_bars.py", section="Source")` 读取完整脚本。
用 `disclose("measure/bars/window/stars", level=2)` 查看窗口法的要求。
已有剖面只有具备所需列时才支持另一种峰值环估计。

成员 L3 和 L4 的 `origin` 可为 `member`（独立说明）、`owner`（实际接收类）、`registration`（对应注册项）或 `contract`（接口约定）。共享说明保留来源。调用模板中的 `receiver`、`cls` 和参数需要先准备好，模板只核对签名。注册项复用公开 API 时可沿 `entry` 和 `source_section` 查阅。目录以外的材料仍可能返回 `unavailable`。签名 `?` 表示未知。用 `disclose("registry", section="Scope")` 查看默认注册项限制。形似文件名的路径是目录键，读取器不会打开调用者指定的文件。

## 更新发布资源

新增测量只需实现工具并写好[规范 docstring](docstrings.zh-CN.md)。用可选的 Discovery 段声明科学查询路径，无须另填专题表和矩阵。原有的人工整理分支、[行动指南](actions.zh-CN.md)和[恒星棒规则](bars.json)继续生效。刷新时需要完整的开发环境和本地原生扩展，仅在可信的代码库上执行。

```sh
uv run --no-sync python scripts/refresh_disclosure.py
uv run --no-sync python scripts/refresh_disclosure.py --check
```

第一条命令（或 `make disclosure`）依次生成 API 清单、默认注册表和核心资源。第二条命令只检查是否过期，已纳入 `make check`。通过 `uv run --no-sync pre-commit install` 安装钩子后，相关提交前会自动刷新。检查并暂存生成文件，再与代码一起提交。发布时重新构建安装包。首次查询加载模式版本 2 的目录，进程内保持不变。更新后请启动新进程。运行时动态注册不会改写已发布的目录。
