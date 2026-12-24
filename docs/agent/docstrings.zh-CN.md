# 科学 API 文档字符串规范

[English](docstrings.md) · [分析指南](README.zh-CN.md) · [审计](audit.zh-CN.md) · [架构决策](../adr/0059-progressive-disclosure.zh-CN.md)

源码使用英文 NumPy 风格文档字符串。指南与完整工作流保留中英文配对版本。第一句话要能区别相邻方法，智能体可能只读到这一句。

## 公开接口的内容约定

1. **一句话摘要**。用一个以英文句号结尾的句子说明操作、物理量及区别于其他方法的范围或估计方式。结果类说明数据产品和适用范围。
2. **补充说明**。写明最低输入、前提及选择理由。涉及粒子时说明粒子族、选区、必需与条件字段、几何、中心、方向、速度参考系和单位。注明会影响选择的原地修改、读写、开销和可选依赖。影响选法的限制放在公式前。
3. **Parameters**。对齐实际签名，含继承的仅关键字参数，如 `source`。省略 `self` 与 `cls`。注明类型、允许值、默认值含义、裸数单位、形状、边界和可传入计算器的参数。只有语义和限制都一致时才合并条目。区分构造参数和执行时读取的字段。摘要中不重复手写签名。
4. **Returns** 或 **Yields**。说明类型、维度顺序、单位、字典键、状态、掩码、缺测和退化行为。计算器说明 `.run(sim).value` 对应的测量值，直接调用 `calc(sim)` 也返回该值。区分配方、测量值、`Result` 与归档引用。结果记录使用 **Attributes**，涵盖可选字段和出现条件。
5. 适用时写 **Raises** 和 **Warnings**。区分无效请求与正常未检出，说明何时停止、零值的含义和预期返回 NaN 的情况。
6. **See Also**。列出可衔接的上下游操作，解释相邻方法之间的差异。同名接口写完整公开路径。仅有关联链接不能保证类型、形状、参考系或科学约定相容。
7. **Notes**。给出物理定义或公式，定义符号、正负号、单位、权重和归一化。描述实际估计方法、选择顺序、近似、数值保护和适用范围。说明误差涵盖哪些来源。公式可用字面表达式或原始字符串中的数学标记。长推导链接到专题指南。引用方法用 **References**，有可核实的章节或公式编号时注明。
8. **Examples**。包含导入、最小计算及可观察的检查。指明预载输入。用确定性测试样本验证示例，或让示例独立运行。高阶组合、回放和性能对照放在关联指南和可执行脚本中。说明性伪代码需明确标注。

标题独占一行，下一行用相同长度的短横线。不适用的章节可以省略。委托其他实现的公开方法仍需说明自己的参数。

## 按角色选择内容

| 角色 | 除摘要外读者还需要了解的内容 |
| --- | --- |
| 测量类或数值函数 | 参数（如有）、返回值、科学约定、Notes 中的估计方法和失效条件、实际示例 |
| 配方、Filter 或 Transform | 顺序、目标与作用域、保留字段、副作用和恢复时机 |
| Post 或后处理器 | 上游值类型、必需列和条件、输出形状、直接处理与绑定配方的区别、离线限制 |
| 结果、记录或配置 | 属性或构造选项、维度、单位、有效性、生命周期和读取示例 |
| Pipeline、研究或存储 | 共享依赖、身份、缓存或快照语义、写入和回放限制 |
| 成像或绘图 | 轴顺序、物理范围、采样与显示的区别、返回对象和显示依赖 |
| 扩展协议或私有辅助函数 | 合同和特殊不变量。内部数值细节靠近实现编写 |

## 实例与检查

[FourierModes 类](../../pynbodyext/properties/structure/bars.py)区分粒子输入与构造选项。[bar_structure](../../pynbodyext/calculate/bins/_measurements/_bars.py)展示离线函数的写法。[DehnenResult](../../pynbodyext/properties/bar_pattern_speed.py)展示可选属性。[GridProfiles.bar](../../pynbodyext/calculate/bins/profiles.py)展示实例方法。[文档示例测试](../../tests/test_bar_docstrings.py)使用八颗恒星和 `rings`。[高阶工作流](bars.zh-CN.md#verify)使用另一份样本。

十个试点对象会对照实际签名或字段注解检查名称、检查章节，并逐条执行示例，不允许跳过。[科学测试](../../tests/test_stellar_bars_example.py)核对数值意义。
[包级检查](../../tests/test_package_docstring_contracts.py)还覆盖 properties 索引中的每个名称、运行记录的字段说明以及所有导出类和函数的摘要与示例。对于引擎创建的类型，用实际调用方展示如何查看它的作用。示例需要预先加载快照、结果或会话时应明确说明。

沿用人工维护的测量表时，在 [topics.json](topics.json) 中写入双语入口和输入检查。把计算定义与适用范围放在实现该方法的 API 的 Notes 中，在 See Also 里指明可衔接的上下游操作。专题读取时复用这些段落。Examples 中给出公开导入方式、物理假设和可核对的输出。需要预载输入时，在 `tests/test_science_docs_*.py` 内同时验证样本和示例。[跨分支组合示例](workflows.zh-CN.md)须可独立运行，双语代码一致。[专题测试](../../tests/test_topic_disclosure.py)沿安装包的引用读取并执行组合。覆盖率本身无法证明科学有效性。

## 用 docstring 声明新工具

在非私有模块中给公开类或函数写英文摘要，以句号结束。用 Parameters、Returns（或 Yields）、See Also、Notes 和 Examples 分别说明输入、输出、衔接方式、定义和带 `>>>` 的用例。对计算器写清模拟数据需求、参考系、单位、加权和退化情况。用真实小样本验证示例。方法和属性若改变估计量、几何、单位或无效值规则，应单独写 Notes 和 Examples。纯调用入口可以复用所属类的工作流。

通过公开导出即可进入 API 目录。要加入分析目标与输入矩阵，在类或函数 docstring 末尾追加一段英文 JSON。没有 `__all__` 的模块可借此声明公开工具。已有显式导出列表时仍须公开导出。

```text
Discovery
---------
{"family":"measure/gas/flows","goal":"wind_mass","source":"particles",
 "requires":["mass"],"checks":{"units":"Mass must convert to Msol."},
 "scope":"Use only preselected outflow gas."}
```

`family` 指定已有分支。创建新分支时使用现有专题下的新路径并给出 `family_title`。目标和输入使用小写标识符，`requires` 列出所需字段，`checks` 记录不能仅靠字段名判断的条件，`scope` 给出适用范围。可用 `title` 命名目标。组合方案同时给出 `via` 和 `how`。多个声明用数组。已注册的操作可用独立对象 `{"registration":"registry/derived/my_quantity"}` 指向其文档。注册逻辑仍归实现负责。重复路径、冲突或不存在的注册项会使构建失败。参见[完整计算器测试](../../tests/test_disclosure_add_tool.py)和[刷新步骤](disclosure.zh-CN.md)。
