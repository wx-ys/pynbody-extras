# 规划一次模拟分析

[English](README.md) · [包导航](../../pynbodyext/README.zh-CN.md) · [恒星棒试点](bars.zh-CN.md)

从安装包的 [`pynbodyext.disclose()`](disclosure.zh-CN.md) 开始。浏览[五级行动](actions.zh-CN.md)，每次按需读取一节。
可以用 `disclose("measure/gas", section="Workflow", lang="zh-CN")` 查看[七个组合示例](workflows.zh-CN.md)中的气体分析，
也可以用 `disclose("measure/gas/flows", section="Definition")` 单独查看流率的定义。

通过[目标与输入矩阵](matrices.zh-CN.md)比较已有产品和粒子测量路径。先确定目标量、可用数据和参考系。候选方法对应不同物理量时，先明确选择再写代码。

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

## 在源码仓库中选择恒星棒测量方法

若要额外核对声明的输入，可用[试点选择脚本](../../scripts/bar_discovery.py)。脚本仅依赖标准库和包内目录。
从仓库根目录运行，脚本读取声明并打印 JSON，不打开快照，也不执行返回的调用。

```sh
python scripts/bar_discovery.py
python scripts/bar_discovery.py --goal speed
python scripts/bar_discovery.py --entry pynbodyext.properties.DehnenBar --section science
python scripts/bar_discovery.py --goal peak --source grid --geometry rxy --fields A2,angle2
python scripts/bar_discovery.py --goal window --source stars --fields pos,mass,vel --frame confirmed --section science
```

- 已知名称时用 `--entry` 直接读取摘要或指定章节。查阅文档不会判断数据可用性。用 `--goal` 检查任务条件。
- `choose` 表示需要明确转速的定义。`blocked` 列出不符合或缺失的条件。`verify` 列出未知项。`ready` 表示所声明的条件匹配。
- `stars` 使用已准备好的 `sim.star`，涉及圆环时还需选定 `rxy` 分箱配方 `rings`。
  `grid` 使用带边界的实时或归档恒星分箱结果。`profile` 使用名为 `profile` 的独立 `ProfileData`。两者都需要提供实际分箱轴。
  `modes` 使用名为 `data` 的 `FourierModes` 结果字典，
  用 `--mode2 confirmed` 确认有且只有一个二阶模式。字段覆盖情况未知时省略 `--fields`。
- 只有在[核对选区、单位和参考系](bars.zh-CN.md#inputs)后才使用 `--frame confirmed`。
  对已匹配的入口用 `--section call`、`science` 或 `example` 单独展开。组合与数值验证见[对照示例](bars.zh-CN.md#verify)。

维护时请查阅 [API 审计](audit.zh-CN.md)、[文档字符串规范](docstrings.zh-CN.md)和[渐进式披露架构](../adr/0059-progressive-disclosure.zh-CN.md)。
