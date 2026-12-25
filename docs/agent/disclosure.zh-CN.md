# 从安装包目录中选择工具

[English](disclosure.md) · [分析指南](README.zh-CN.md) · [编写规范](docstrings.zh-CN.md) · [ADR-069](../adr/0069-flat-disclosure.zh-CN.md)

`pynbodyext.disclose()` 默认返回选择 ID 到英文摘要的扁平字典。读取安装快照只依赖标准库。
读取名称、契约和代码示例时不会启动计算或导入可选科学后端。

## 按能力类型与宿主选择

```python
from pynbodyext import disclose

tools = disclose()
assert "calculator/BinND" in tools
assert "filter/Sphere" in disclose(kind="filter")
assert "transformer/AlignVec" in disclose(kind="transformer")
assert "post/profile.bar" in disclose(kind="post", system="profile")
assert "post/image.smooth" in disclose(kind="post", system="image")
page = disclose(kind="calculator", compact=False, limit=10)
assert len(page["items"]) == 10 and page["next_offset"] == 10
```

`kind` 描述能力类型。calculator 包括测量与单源后处理计算器。筛选器、变换器和流水线分别列出。
Post 可直接处理测量值，也可绑定计算计划。`calculator/ImageClumps` 与 `post/image.clumps` 虽然都可以用
ImageClumps 导入，但代表不同能力。有歧义的短名会抛出列明候选 ID 的 KeyError。优先保存列表返回的 ID。
选择 ID 与 Python 导入路径、存储中的配方身份相互独立。

`system` 表示宿主。`graph` 代表通用计算图，`binnd` 代表网格，还可按需选择
`profile`、`image`、`volume`、`observation`、`field` 和 `value`。`query="smooth"` 在名称、
别名或摘要中查找子串，忽略大小写。`level=0` 只列 ID，默认返回全部匹配项。
`compact=False` 返回 items、total 和 next_offset。下一页传入相同的筛选条件及该偏移量，
末页 next_offset 为空值。每页可指定 1–100 条，None 表示全部。

## 从派生列追溯工厂

```python
from pynbodyext import disclose

columns = disclose(kind="derived", axes=("rxy",))
assert "binnd/derived/A2" in columns
assert "binnd/derived/A2" not in disclose(axes=("r",))
info = disclose("binnd/derived/A2", level=2)["details"]
assert info["particles"] == ["pos", "mass"] and not info["allow_sph"]
factory = disclose("binnd/query/" + info["factory"], level=2)["details"]
assert "A2" in factory["outputs"]
assert "fourier_amplitude" in factory["outputs"]
assert "binnd/derived/fourier_amplitude" not in columns
```

binnd 中可选 `derived`、`query`、`statistic`、`bin_transform`、`axis` 或 `syntax`。
`view` 列出图像接收者。`abs` 等字段变换与粒子变换器分开。语法示例仅展示部分可用表达式。
插值百分位数和经验分布广义逆的定义分别保留。

`axes` 按顺序检查声明的物理坐标，不判断现场条件、SPH 输入、单位、粒子族或参考系。
计划使用 `plan.queries.describe(key)`，实时网格使用 `grid.queries.properties()`，
读取存档前检查 `saved.keys()`。工厂的输出是各种参数下可能选择的列，包含隐藏列。
可从列的 `selector` 查看选择示例。通过 `include_hidden=True` 或精确 ID 查看隐藏记录，
实际计算中仍通过工厂构造请求。

## 阅读契约或单个章节

```python
from pynbodyext import disclose

key = "post/profile.bar"
contract = disclose(key, level=2)["details"]
assert contract["requires"] == ["A2", "angle2"]
assert contract["conditional_requires"]["pattern_speed"] == ["pattern_speed2"]
text = disclose(key, section="Notes", max_chars=80)
assert len(text["content"]) <= 80
assert ">>>" in disclose(key, level=4)["content"]
assert "PeakBar" in disclose(key, level=5)["implementation"]
assert "source" in disclose("calculator/BarStructure", level=2)["signature"]
```

| 层级 | 内容 |
| --- | --- |
| L0 | 选择 ID |
| L1 | 摘要与概览 |
| L2 | 实际签名、含 Other Parameters 的参数、返回值、属性、异常、注册约束 |
| L3 | 补充描述、Notes、Warnings、References 和已声明的条件依赖 |
| L4 | Examples 和 See Also。执行前核对预载条件 |
| L5 | 实现、源码位置、别名和扩展指引 |

用 `section=` 单独读一个标题，不同时传入 `level=`。用 `start=` 接续 `next_start`，
每次可取 1–16000 个字符。`requires` 表示默认设置下的上游列，空值表示需要指定配置，键不存在
表示未声明，空列表不能证明无需粒子输入。

## 迁移与发布检查

模式 3 直接替换五行动根入口，移除领域、目标、输入源及证据路由。
请直接查询工具并独立核对科学条件。用 `disclose("api", role="function", compact=True)`
检索默认工具之外的参考条目，用 `disclose("pynbodyext.calculate.Bin1D", role="method", compact=True)`
查看绑定方法。仍可按指南或示例的文件路径查询，例如 `disclose("docs/agent/workflows.md", section="gas")`。
公开 Python 导入方式保持不变。运行时快照不会扫描本地插件，变动提供者后需重新构建。

```sh
python scripts/build_disclosure.py --audit-docs
python scripts/refresh_disclosure.py
python scripts/refresh_disclosure.py --check
```

[编写规范](docstrings.zh-CN.md)说明校验条件。[审计指南](audit.zh-CN.md)区分完整参考清单与默认工具列表。
