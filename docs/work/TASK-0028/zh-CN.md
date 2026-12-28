# TASK-0028 · 更新入门指南并整理任务归档

## 背景

根目录指南在安装之前介绍数据库，专题索引漏掉了部分示例，一些决策还指向旧文件。已有合并记录的工作仍出现在待办列表。

## 目标

让读者从安装快速走到第一次测量，并能找到历史依据。

## 验收标准

- [x] 双语入口涵盖安装、第一次计算、现行工具目录和全部专题指南。
- [x] 核对示例和本地链接，区分已实施决策、提案与已替代流程。
- [x] 依据合并和验收记录核对待办，保留未完成的验证。
- [x] 仅归档已满足保留要求的完成项，双语月表指向含完整工作项的提交。保留追加式日志，刷新索引和随包指南。

## 测试计划

检查导航，运行示例，在 Git 中核查归档文件，在 Windows 上执行 Makefile 对应检查。

## 非目标

不改动科学方法、公开接口或保留期。

## 结果

[入门指南](../../../README.zh-CN.md)用三颗恒星串联分箱、半质量半径、二维图和离线工具查询。
[进阶示例](../../particle_recipes.zh-CN.md)共用一份含恒星、气体和暗物质的合成快照。
[分析索引](../../README.zh-CN.md)涵盖全部专题指南。

归档提交 `af9e956` 为 16 项工作追加双语月表记录，指向保留完整资料的 `b06fdef`。
另有 61 项经核对验收记录后从待办中移除。[身份解析方案](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0005/zh-CN.md)仍待决策，
[真实 TNG 对照](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0006/zh-CN.md)仍需参考数据。详见[验证记录](handoff.md)。

[PR #147](https://github.com/wx-ys/pynbody-extras/pull/147) 一并提交了归档记录和更新后的指南。
