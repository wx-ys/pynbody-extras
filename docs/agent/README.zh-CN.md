# 规划一次模拟分析

[English](README.md) · [包导航](../../pynbodyext/README.zh-CN.md) · [恒星棒分析](bars.zh-CN.md)

从安装包的 [`pynbodyext.disclose()`](disclosure.zh-CN.md) 获取工具 ID 与英文摘要。
可以按类型和计算系统筛选，再读取单项的输入契约、定义或示例。先确定要测的物理量、可用数据和参考系。
若多个估计量含义不同，先比较[测量定义](bars.zh-CN.md#choose)。

```python
from pynbodyext import disclose

filters = disclose(kind="filter")
profiles = disclose(kind="post", system="profile")
flux_definition = disclose("calculator/RadialMassFlux", section="Notes")["content"]
gas_example = disclose("docs/agent/workflows.md", section="gas")["content"]
```

下表是阅读建议。可从[七个组合示例](workflows.zh-CN.md)选择接近的用例，
或参考[实现测量的五种方法](actions.zh-CN.md)判断何时需要新增代码。

| 任务 | 优先阅读 |
| --- | --- |
| 检查数据、选择粒子、设置参考系 | [AREPO](../arepo.zh-CN.md) · [筛选](../../pynbodyext/filters/README.zh-CN.md) · [变换](../../pynbodyext/transforms/README.zh-CN.md) |
| 测量星系结构 | [恒星棒](bars.zh-CN.md#choose) · [形状与尺寸](../../pynbodyext/properties/README.zh-CN.md) |
| 分析动力学 | [旋转、稳定性和棒](../fields_and_dynamics.zh-CN.md) · [引力](../../pynbodyext/gravity/README.zh-CN.md) |
| 追踪气体与反馈 | [云团与输运](../gas_dynamics.zh-CN.md) · [外流](../formation_and_feedback.zh-CN.md) |
| 分析恒星族 | [恒星形成史](../formation_and_feedback.zh-CN.md) · [星光](../conservative_starlight.zh-CN.md) |
| 追踪演化和环境 | [演化史](../gas_and_histories.zh-CN.md) · [环境](../environments_and_spectra.zh-CN.md) |
| 比较星系样本 | [匹配、叠加和不确定性](../galaxy_populations.zh-CN.md) |
| 模拟观测与制图 | [场景](../../pynbodyext/viz/README.zh-CN.md) · [面板](../observation_panels.zh-CN.md) |
| 复用与回放测量 | [数据库和研究](../database.zh-CN.md) · [结果存储](../../pynbodyext/calculate/store/README.zh-CN.md) |
| 开发新测量 | [分箱和 Post 扩展](../../pynbodyext/calculate/bins/README.zh-CN.md) · [计算图](../../pynbodyext/calculate/README.zh-CN.md) |

## 如何选择恒星棒测量方法

```python
from pynbodyext import disclose

ring_fields = disclose(kind="derived", axes=("rxy",))
bar = disclose("post/profile.bar", level=2)["details"]
assert {"A2", "angle2"} <= set(bar["requires"])
assert "pattern_speed2" in bar["conditional_requires"]["pattern_speed"]
window = disclose("calculator/DehnenBar", section="Notes")["content"]
```

- 要从剖面测量形状，先检查 `rxy` 分箱的边界和 `A2`、`angle2` 两列。估计峰值环转速还需要 `pattern_speed2`。
  目录只能核对声明的几何约束。使用存档时检查实际保存的列和版本。
- 若已有 `FourierModes` 结果，先确认其中有唯一的二阶模式，再使用 `bar_structure(data)`。
  Dehnen 窗口法需要逐粒子位置、质量和速度，无法仅凭这几列恢复。
- 根据[输入条件](bars.zh-CN.md#inputs)核对选区、单位和参考系。组合与数值验证见[对照示例](bars.zh-CN.md#verify)。

维护时请查阅 [API 审计](audit.zh-CN.md)、[文档字符串规范](docstrings.zh-CN.md)和[扁平目录架构](../adr/0069-flat-disclosure.zh-CN.md)。
