# TASK-0012 · 梳理源文件归属并分开中英文指南

[English](en.md) · [验证记录](handoff.md)

## 范围

贡献者从[仓库地图](../../../README.zh-CN.md#仓库地图)选择语言后，应当能从公开名称查到实现和测试。
原先包内英文默认路径打开的是中文说明，示例脚本散在文档中，两个测量脚本还要导入第三个测量脚本来选择源码目录。

## 验收标准

- [x] 默认维护指南和包指南使用英文。保留同目录中文译本和双向链接，两个语言入口都能独立到达各层目录。
- [x] 按分析任务归类公开测量。核对中英文索引中的每个名称与来源模块实际导出的对象。
- [x] 用英文文档字符串介绍 Python 模块。保留包导入路径、公开名称、历史配方身份与科学定义。
- [x] 将可执行分析归入 [examples](../../../examples/README.zh-CN.md)，数值对比归入 [benchmarks](../../../benchmarks/README.zh-CN.md)，同步更新当前链接和复现命令。
- [x] 运行三个示例，对照迁移前三套测量结果。核对独立帮助、存档单位与 PPV 精确比较。

## 实现

[物理量索引](../../../pynbodyext/properties/README.zh-CN.md)与 `properties.__all__` 使用相同的七组主题。
各模块保留原有分层。三个测量入口均保留 `--source`、`--snapshot`、`--repeats`、`--save` 和 `--compare`。
独立运行的 SQLite CI 程序保留在 `scripts/`。历史决策、双语工作项索引和原有交接命令保留其原始格式。

## 验证

参见[导航测试](../../../tests/test_package_guides.py)、[对比脚本测试](../../../tests/test_measurement_benchmarks.py)和[交接记录](handoff.md)。

## 结果

[包导航](../../../pynbodyext/README.zh-CN.md)串联了双语指南、实现位置和针对性测试。

[PR #91](https://github.com/wx-ys/pynbody-extras/pull/91) 于 2026-12-21 合并（`a39852d`）。[验证记录](handoff.md)
