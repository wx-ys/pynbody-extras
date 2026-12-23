# 查询安装包内的分析目录

[English](disclosure.md) · [五级行动示例](actions.zh-CN.md) · [科学 API 契约](docstrings.zh-CN.md) · [ADR-060](../adr/0060-packaged-disclosure.zh-CN.md)

安装核心包后即可调用 `pynbodyext.disclose`。浏览时无需源码仓库或快照。外部 Agent 自行选取测量方法、决定编写和运行哪些代码。函数仅返回兼容 JSON 的数据，不运行示例，也不判断真实数据是否满足前提。

## 选择行动

```python
from pynbodyext import disclose

root = disclose(lang="zh-CN")
actions = root["children"]
options = disclose("measure", lang="zh-CN")
topics = disclose("measure/dynamics", lang="zh-CN")
hits = disclose(query="恒星棒", lang="zh-CN", limit=3)
```

从 `measure` 开始。定义不清或缺数据时，先澄清。根据 `advance_when` 决定是否进入 `next`，满足需求即可停止。

| 路径 | 判断依据 |
| --- | --- |
| `measure` | 现有专用测量是否符合物理定义、参考系和可用字段？ |
| `compose` | 能否组合已有的筛选、变换、测量和测量结果？ |
| `derive` | 注册分箱派生字段或对已有值进行后处理，能否补上所需变换？ |
| `calculator` | 实现定义是否必须直接读取粒子？ |
| `native` | 正确实现是否未达到具体性能目标，且性能剖析已定位到某个计算核？ |

用 `disclose("derive", section="Example", lang="zh-CN")["content"]` 单独查看一个步骤。每级都有在同一个恒星盘上独立验证的示例。上表描述实现选择的顺序。[ADR-059](../adr/0059-progressive-disclosure.zh-CN.md) 描述每个选择需要读取的细节深度。

## 不知道函数名时怎样找到测量路径

用物理量和已有数据类型组成短语。以周期网格的速度谱为例。

```python
from pynbodyext import disclose

page = disclose(query="periodic velocity spectrum", routes=True, limit=3)
options = page["children"]
for option in options:
    print(option["path"], option["title"], option["requires"])
```

先比较候选项。选中路径后，`disclose(path)` 给出最终调用的签名、适用范围、前提和上游操作。对照 `details.requires` 核实已有字段和参数，包括给定的半径或分箱边界。仅在概览中使用 `fields` 和 `checks`。另用 `disclose(path, section="Output")` 查返回值。API 页面也可使用有对应正文的路径章节名。例如，`Output` 对应 `Returns` 或 `Yields`，原始标题见 `source_section`。API 的 `Inputs` 描述函数参数，测量路径的 `Inputs` 描述整个流程的起始输入。

`goal` 和 `source` 只使用矩阵列出的准确标识。省略路径时，唯一匹配的组合可以直接打开。若有多个匹配，先选定返回的路径再提交证据。可复现流程应保留完整路径，以免新增路径也使用同一组标识。

`routes=True` 在中英文路径标题、输入名称、API 摘要和前提中检索。按单词和相邻汉字对排序，较少出现的词及标题匹配权重更高。词面匹配无法判断否定、核实单位或保证同义词覆盖。建议用短语，可以指定专题路径缩小范围，用 `next_offset` 继续翻页。没有合适结果时先浏览矩阵，或用普通 `query` 查 API 与指南，再判断是否需要扩展。

## 从输入追踪到物理定义

```python
from pynbodyext import disclose

goals = disclose("measure/bars", lang="zh-CN")["children"]
sources = disclose("measure/bars/window")["children"]
route = disclose(sources[0]["path"])
requirements = route["details"]
entry = requirements["entry"]
overview = disclose(entry)
notes = disclose(entry, section="Notes")["content"]
```

窗口估计需要恒星的位置、质量和速度。检查居中、正视、静止系和单位一致性，再核对 `detected`、`reason` 及转速是否有限。已保存的径向剖面可以用于另一种峰值环估计，具体限制见 `measure/bars/peak/profile` 和 `registry/posts/profile.bar`。两者对应不同估计量。路径列出所需证据，无法确认实际输入是否满足要求。

## 按科学专题查找

在 `measure` 下选择一个专题。七个专题的查询方式相同。在专题层读取[组合工作流](workflows.zh-CN.md)，或进入其下的测量分支查看具体方法。

```python
from pynbodyext import disclose

task = "measure/gas/flows"
route = disclose(task, lang="zh-CN")
entry = route["details"]["entry"]
formula = disclose(task, section="Definition")["content"]
example = disclose(task, section="Example")["content"]
workflow = disclose("measure/gas", section="Workflow", lang="zh-CN")["content"]
```

此处推荐的入口是 `pynbodyext.properties.RadialMassFlux`。先核对 `details` 中的 `requires` 和 `check`，再用 `disclose(entry)` 查看签名。如果目标是分相输运，还需比较同一分支的其他子项。[分支清单](topics.json)给出建议起点。用 `disclose(route["matrix"], lang="zh-CN")` 查看[目标和输入选项](matrices.zh-CN.md)，或通过 `disclose(task, goal="shell_flux", source="particles")` 查询单个球壳所需的输入和检查项。动力学的相关分支共用原 `measure/bars` 路径。

| 分支节名 | 关联的 API 文档 |
| --- | --- |
| `Inputs` | `Parameters` 给出构造或调用参数。粒子字段要求另见 `details` 和 `Definition`。 |
| `Definition` | `Notes` 中的定义、算法与适用范围 |
| `Output` | `Returns` 中的测量结果 |
| `Composition` | `See Also` 中可以衔接的操作 |
| `Example` | `Examples` 中的预载输入、调用和结果检查 |

关联章节返回原始的 `entry` 和 `source_section`。专题概览和组合流程提供中英双语，API 章节返回 `lang="en"`。`compose` 下的输入准备、流水线、分箱、观测和回放也提供相同链接。`derive`、`calculator`、`native` 的 `Example` 保留原有行动示例，用 `Worked example` 读对应的 API 示例。

## 按需读取细节

组合测量可从 `compose/prepare`、`compose/pipeline`、`compose/bins`、`compose/observe` 或 `compose/replay` 进入。类概览将方法放在单独的子节点中，展开即可看到包括继承成员在内的可用方法和属性。

- 从 `children` 和 `references` 取出标识并传给 `path`。形似文件名的标识是目录键，读取器不会按此路径打开文件。根节点引用 `api`、`registry`、`guides` 和 `examples`。`api` 树覆盖完整审计，优先选择有文档的公开导出。目录中的私有定义、候选项和未列出名称没有公开接口保证。
- `query` 按名称、主题、关键词或摘要进行忽略大小写的子串匹配。指定分支后只在该分支内查找。同名对象需要核对限定路径。已知公开名可直接查，如 `disclose("pynbodyext.properties.FourierModes.run")`。显式 `api/` 键定位源码定义，含同名模块。若有 `Aliases` 节，可查看导入路径和方法所属类。
- API 概览包括摘要、签名、文档状态和可读章节。`?` 表示无法取得签名，符号默认值说明省略参数时的行为。按实际列出的章节读取，如前提 `Description`、参数 `Parameters`、返回值 `Returns`、公式及算法 `Notes` 或示例 `Examples`。完整脚本用 `disclose("examples/stellar_bars.py", section="Source")`。指南首节包含后续章节共用的准备步骤。
- `lang="zh-CN"` 优先使用已有中文版本。通过返回的 `lang` 确认回退语言，按该语言的原始节名查询。API 文档字符串为英文。列表用 `offset=next_offset` 翻页，正文用 `start=next_start` 续读同一节，直至对应键消失。默认每次最多返回 12 个条目或 4,000 个字符。字符数与模型 token 数不同。
- `disclose("registry", section="Scope")` 给出默认注册表范围。隐藏列用于工厂函数。实际几何、版本和插件可用性需要单独确认。文档缺失或依赖为空均不能证明适用。

## 更新发布资源

同步维护中英文物理量表，专题分支从这些表生成。让[行动指南](actions.zh-CN.md)、[恒星棒规则](bars.json)和公开 [docstring](docstrings.zh-CN.md) 与已验证的示例一致。在完整开发环境中依次运行以下命令。

```sh
python scripts/audit_api.py
python scripts/audit_registries.py
python scripts/build_disclosure.py
python scripts/build_disclosure.py --check
```

将生成的清单、注册表、核心包资源与原文一并提交。模式版本 1 标识披露格式，包版本标识所描述的发行版本。首次查询时将目录加载到内存，进程运行期间保持不变。
