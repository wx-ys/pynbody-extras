# TASK-0016 · 审计公开 API 并以恒星棒分析试点渐进式披露

> **历史记录。** 本文记录旧版工具发现试验。现行 [ADR-069](../../adr/0069-flat-disclosure.zh-CN.md) 以扁平目录替代原来的行动和主题路由。用法见[随包指南](../../agent/disclosure.zh-CN.md)。

[English](en.md) · [验证记录](handoff.md)

## 范围

分析智能体需要找到科学测量方法、核对输入并复用已有计算。包指南说明了职责，但导出名可能指向结果、配置、函数或计算节点，另有部分查询通过注册表提供。

## 验收标准

- [x] 提供可复现的全包清单，含导出路径、别名与同名冲突、源码位置、角色、公开成员、文档缺口和内置查询操作。说明口径和限制。
- [x] 按角色制定 NumPy 风格文档字符串规范，明确各披露层的信息来源。任务导航与 Python 导入、配方身份和执行相互独立。
- [x] 以恒星棒为试点，提供双语决策指南、机器可读的选择规则、按需读取、通过检查的文档字符串和可复现实例。区分几何条件、可用列、粒子访问、参考系、估计方法与误差。
- [x] 验证可计算、意图不明、条件不足、归档数据、组合和未检出场景。保持公开行为、导入、数值算法、依赖边界和存储配方不变。

## 验证

先用失败测试明确合同，再检查生成结果可复现性、签名、示例、指南链接、Makefile 标准检查及全量测试。试点使用合成恒星盘。
正式发现 API、MCP 服务、全包文档字符串迁移和模型基准另行处理。参见 [TASK-0012](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0012/zh-CN.md) 与 [TASK-0015](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0015/zh-CN.md)。

## 结果

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) 于 2026-12-24 合并（`36f0446`）。[验证记录](handoff.md)

参见[审计](../../agent/audit.zh-CN.md)、[按角色编写文档的规范](../../agent/docstrings.zh-CN.md)、
[ADR-059](../../adr/0059-progressive-disclosure.zh-CN.md)与[恒星棒工作流](../../agent/bars.zh-CN.md)。
[选择脚本](https://github.com/wx-ys/pynbody-extras/blob/36f0446e555ac1fa7acdba14e773c1b0fcfb3285/scripts/bar_discovery.py)按输入类型和目标选取方法，也可按名称只读一个试点入口的文档。
试点覆盖十个入口。五个改过的库文件剥离文档字符串后，语法树与 08388d3 一致。

验证结果与限制见[交接记录](handoff.md)。
