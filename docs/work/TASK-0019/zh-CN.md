# TASK-0019 · 重整科学计算源码并保持公开契约

> **后续变更。** 此处的导入兼容性结论适用于 PR #136。现行 [ADR-067](../../adr/0067-framework-boundaries.zh-CN.md) 已移除仅用于旧路径迁移的别名。

[English](en.md) · [设计决策](../../adr/0061-scientific-source-layout.zh-CN.md) · [验证记录](handoff.md)

## 目标

让科学计算功能更容易定位。基线 d43a4b8 的 properties 和 calculate/bins 分别有 72 和 62 个直属 Python 文件。多项测量绕道气体柱密度模块取得单位换算。保留现有调用、数值定义、存储和可选依赖边界。

## 验收标准

- [x] P0. 移动源码前保存导出、调用签名、配方重放、注册表与数值基线。
- [x] P1. 直接引用共用数组校验，分离环境测量与共享几何。
- [x] P2. 分开笛卡尔投影几何、SPH 内部实现、分箱科学内核与查询调度。
- [x] P3. 从星表开始按领域组织测量，保留公开及历史导入路径、记录类型和发现入口。
- [x] P4. 集中交互控制模块，并与数据产品层共用网格写入逻辑。
- [x] P5. 检查依赖方向、源码导航、全新进程导入和迁移一致性。更新双语指南，运行仓库检查和全量测试。

## 源码布局

[测量导航](../../../pynbodyext/properties/AGENTS.zh-CN.md)列出七个领域子包。
[分箱导航](../../../pynbodyext/calculate/bins/AGENTS.zh-CN.md)区分投影几何、SPH 执行和测量内核。
[交互控制](../../../pynbodyext/viz/interactive/)和[字段写入](https://github.com/wx-ys/pynbody-extras/blob/3be1a4f67b9c1481fe7f55474826c70bd5ef921d/pynbodyext/properties/_field_blocks.py)分别维护。

| 目录 | 调整前直属 Python 实现文件 | 调整后 |
| --- | ---: | ---: |
| properties | 72 | 20 |
| calculate/bins | 62 | 51 |
| viz | 24 | 21 |

统计包含包初始化文件。全包的 Python 文件总数从 343 增至 357。
properties 另保留 54 个类型转发存根，让原有平铺导入仍能接受静态检查。
[领域测试](../../../tests/test_property_domains.py)检查模块身份，并比对存根与源码导出。
[布局测试](../../../tests/test_scientific_layout.py)覆盖依赖方向、历史记录键和 pickle 引用。

## 验证

在同一原生扩展、快照和数值输入下对照。检查类型还原、完整哈希、单位、随包披露及冷启动。计算与导入改动提交人工评审。

## 本地验证

在 Windows 下启用 SQLite 与 PostgreSQL，快速测试 6,980 项、全量测试 7,051 项均通过。
本次核对的已有 API 路径未发现差异，189 项基准输出及十对 HDF5 文件逐字节一致。
覆盖范围和警告详见[验证记录](handoff.md)。

## 结果

[PR #136](https://github.com/wx-ys/pynbody-extras/pull/136) 实现了
[议题 #135](https://github.com/wx-ys/pynbody-extras/issues/135) 的要求。已有调用可保留原导入路径，
定位源文件时使用领域子包路径。显式重载和模块查找的行为见
[ADR-061](../../adr/0061-scientific-source-layout.zh-CN.md)。
PR #136 已合并至 `3be1a4f`。
