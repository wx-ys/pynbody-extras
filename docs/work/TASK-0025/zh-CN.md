# TASK-0025 · 分离核心框架、共享算法与数据产品入口

[English](en.md) · [ADR-067](../../adr/0067-framework-boundaries.zh-CN.md) · [Handoff](handoff.md)

接受维护者审阅的方案 B。9a64537 的故障注入证明，读取器在模块导入失败后仍可暴露回调。分箱计数、相机、数据库与产品读写仍会加载无关实现。按职责分离，暂不按科学领域分类。

## 验收标准

- [x] P0. 修复失败注册与重试，保留显式覆盖与正常恢复。
- [x] P1. 值类型读取、基本计数、SPH、已存剖面标识分别加载。
- [x] P2. 分离读写、独立分析与具体计算器，延迟可视化和数据库摘要。
- [x] P3. 延迟计算核心导出，隔离可信的装配声明和加载过程。
- [x] P4. 提取不依赖宿主的数值算法，保留原有科学定义。
- [x] P5. 整理共享代码，移除历史导入转发、旧记录别名和文档回退。验证新入口、当前配方和全量测试。

## 维护位置

| 职责 | 源码 |
| --- | --- |
| 内置操作、读取器归属 | [可信声明](../../../pynbodyext/_wiring.py)与[加载过程](../../../pynbodyext/_assembly.py) |
| 分箱成员、缓存列、字段与 SPH 适配 | [分箱框架](../../../pynbodyext/calculate/bins/AGENTS.zh-CN.md) |
| 六类自动发现的宿主扩展、显式导入的独立计算器 | [扩展](../../../pynbodyext/extensions/README.zh-CN.md) |
| 不同宿主共享的数组运算 | [内核](../../../pynbodyext/kernels/README.zh-CN.md) |
| 星表、历史序列与独立分析 | [分析](../../../pynbodyext/analysis/README.zh-CN.md) |
| 文件布局、格式校验与读写 | [数据产品](../../../pynbodyext/products/README.zh-CN.md) |
| 常用测量的公开导出 | [公开索引](../../../pynbodyext/properties/README.zh-CN.md) |

新增宿主操作只需在对应目录放入一个公开模块，宿主在首次使用时发现它。发布时刷新文档和类型提示的生成文件。独立计算器显式导入，暂不要求按科学领域分类。

## 不兼容变更

通过公开索引或实际定义模块导入。六个核心配方的类名称现在以 `pynbodyext.calculate.` 开头。请根据可信定义重新生成配方。读取器不再恢复旧名称、v1 计算器签名和样本表封装，也不再恢复旧版 pickle 布局。已固定的结果可通过保存的引用读取，不执行数据库或文件转换。原始归约通过 `get_statistic(name)` 查找和调用，紧凑日志格式通过名称选择。

六个阶段均已在 Windows CPython 3.11 上完成验证。全量测试通过 7,513 项，安装包测试通过 161 项。详见 [PR #144](https://github.com/wx-ys/pynbody-extras/pull/144) 和[验证记录](handoff.md)。
