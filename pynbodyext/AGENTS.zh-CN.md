# 选择变更归属

[English](AGENTS.md) · [仓库工作流](../AGENTS.zh-CN.md) · [包导航](README.zh-CN.md) · [按框架添加科学扩展](extensions/AGENTS.zh-CN.md)

先[按符号、模块或问题定位](../docs/agent/locate.zh-CN.md)，只打开命中的局部指南、契约段和测试。

| 变更内容 | 维护入口 |
| --- | --- |
| 读取快照、访问粒子族与派生数组 | [快照扩展](snapshots/AGENTS.zh-CN.md) · [粒子输入校验](util/_particle_fields.py) |
| 新增计算器、结果后处理或注册操作 | [按角色选扩展点](../docs/agent/implementation.zh-CN.md) · [扩展宿主](extensions/AGENTS.zh-CN.md) |
| 轨迹、时间轴、原始数值或独立文件 | [历史分析](analysis/AGENTS.zh-CN.md) · [内核](kernels/AGENTS.zh-CN.md) · [数据产品](products/AGENTS.zh-CN.md) |
| 计算节点、执行、分箱查询或内存存储 | [计算框架](calculate/AGENTS.zh-CN.md) |
| 粒子选择、参考系或科学测量 | [筛选](filters/AGENTS.zh-CN.md)、[变换](transforms/AGENTS.zh-CN.md)、[物理量](properties/AGENTS.zh-CN.md) |
| 引力、数值成像或绘图 | [引力](gravity/AGENTS.zh-CN.md)、[成像](imaging/AGENTS.zh-CN.md)、[绘图](plot/AGENTS.zh-CN.md) |
| 场景适配和外置可视化产品 | [可视化](viz/AGENTS.zh-CN.md) |
| 保存与恢复、元数据或数据库方言 | [Database](database/AGENTS.zh-CN.md)、[ORM](orm/AGENTS.zh-CN.md)、[SQL](sql/AGENTS.zh-CN.md) |
| 共享类型、数组或依赖探测 | [通用工具](util/AGENTS.zh-CN.md) |

## 包根目录的文件

- [`__init__.py`](__init__.py) 定义版本并导出[日志器](log.py)。`Database`、`StudyTable` 和 [`disclose`](_disclosure.py) 在首次访问时加载。应用代码不应导入 [mypy 插件](_mypy_plugin.py)。
- [`_sublink_io.py`](_sublink_io.py) 校验 HDF5 列，[sublink.py](sublink.py) 沿树指针遍历，直接导入时不加载计算器。核对[文件读取](../tests/test_sublink_io.py)、[树拓扑](../tests/test_sublink.py)和[独立导入](../tests/test_flat_packages.py)。

## 公开文档

新增或迁移接口时遵循[科学文档字符串规范](../docs/agent/docstrings.zh-CN.md)。
摘要和章节写在实现处。[目录构建器](../scripts/build_disclosure.py)读取最终签名与宿主注册表。
执行 `python scripts/build_disclosure.py --audit-docs` 检查当前源码，再[重新生成并核对发布文件](../docs/agent/audit.zh-CN.md)。
用 `disclose()` 获取从工具标识到英文摘要的扁平映射。类型和系统可以独立筛选，例如
`disclose(kind="post", system="profile")`。详见[读取指南](../docs/agent/README.zh-CN.md)和
[ADR-069](../docs/adr/0069-flat-disclosure.zh-CN.md)。

## 命名与依赖

模块名应说明操作或物理量。文件和函数使用 `snake_case`，类使用 `PascalCase`，
私有辅助模块和函数加前导下划线。模块开头用英文文档字符串说明职责。
在 `__init__.py` 中按功能归类公开名称。移动类之前，检查导入路径、`signature_name` 和历史配方的往返回放。

新增导入前阅读[分层契约](../tests/test_package_layers_contract.py)。
对比 `python tests/import_graph.py --eager --cycles` 和 `python tests/import_graph.py --cycles`，
区分启动导入和延迟导入。更新导航后运行 `python -m pytest tests/test_package_guides.py`。

## 源码归属

[数值内核](kernels/AGENTS.zh-CN.md)处理输入值，[数据产品](products/AGENTS.zh-CN.md)负责数据格式和读写，
[分析函数](analysis/AGENTS.zh-CN.md)组合星表、历史序列与测量结果。
[宿主声明](_wiring.py)列出可信协议，[自动发现](_assembly.py)在首次使用时加载宿主扩展。
独立计算器显式导入。构建发行包时可以按定义路径将其收录到目录，保持包级导出和配方标识不变。
详见 [ADR-067](../docs/adr/0067-framework-boundaries.zh-CN.md)。
