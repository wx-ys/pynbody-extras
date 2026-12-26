# V1 实施记录 · 2026-11-09

本页保留原始交付顺序。当前开发请使用[待办任务](../work/INDEX.md)与[设计索引](README.zh-CN.md)。
已合并的 PR 和测试结果见[集成记录](integration-2026-11-09.md)。

原始规划基线：`5df15dd`，2026-11-09。以下保留原始设计交接顺序。
先读 [设计修订](v1-2026-11-09.md) 与 [审查报告](review-2026-11-09.md)。
每个工作项都有 `en.md`、`zh-CN.md`、`meta.json` 和 `handoff.md`。

## 原实施顺序

工作项的唯一状态来源是对应 `meta.json`。下表是依赖和交付顺序，不替代状态。
预计 PR 数以一项一 PR 为默认；若接口评审要求切分，先更新双语 spec，再切分。

| 顺序 | 工作项 | 一次交付的结果 | 前置 / 开始条件 |
|---|---|---|---|
| 1 | [BUG-0010](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/BUG-0010/zh-CN.md) | object 数组不丢形状/元素边界 | 已复现；可开始 |
| 2 | [BUG-0011](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/BUG-0011/zh-CN.md) | structured 数组可重建或编码前明确拒绝 | BUG-0010；共享 codec 文件，顺序做 |
| 3 | [BUG-0012](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/BUG-0012/zh-CN.md) | 缓存补值清理旧错误 | 已复现；可开始 |
| 4 | [FEAT-0005](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0005/zh-CN.md) | 表格每格保留固定版本来源 | 三项修复 + §5.1 接口评审 |
| 5 | [FEAT-0006](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0006/zh-CN.md) | Run 保存环境和输入位置事实 | §5.2 接口评审；不依赖 FEAT-0005 |
| 6 | [FEAT-0007](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0007/zh-CN.md) | 外部文件引用与显式检查 | codec 修复 + §5.3 接口评审 |
| 7 | [FEAT-0008](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0008/zh-CN.md) | 一个可组合的结果消费协议 | codec 修复 + §6.1 架构评审 |
| 8 | [FEAT-0009](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0009/zh-CN.md) | 多目录下 halo/subhalo 元数据 | §6.2 身份/层级评审；不要求先写 loader |
| 9 | [FEAT-0010](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0010/zh-CN.md) | 显式选择重建与执行 | FEAT-0006 + §6.3/Run 位置归属评审 |
| 10 | [FEAT-0011](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0011/zh-CN.md) | 根快照 JSON job 重放 | FEAT-0006 + §7 清单合同评审 |
| 11 | [FEAT-0012](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0012/zh-CN.md) | 串行研究报告含每格 Run/ref | FEAT-0005/0006 + §7 批处理合同评审 |
| 可提前 | [SPIKE-0001](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/SPIKE-0001/zh-CN.md) | 可评审的完整/轻量发行方案 | 只做文档和临时构建实验，可开始 |
| 发布前 | [TASK-0002](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/TASK-0002/zh-CN.md) | 批准方案的实际安装/平台矩阵 | SPIKE-0001 的发行名称和归属获批 |

“可开始”不表示已经执行。功能项合同现已由用户明确批准并记录 ADR，状态见 metadata；
没有实现的仍不能写成已实现。每项只完成自己的范围，
不要用某项完成代替整个 V1 完成。

## 原定里程碑

- **M0 数据可靠性**：BUG-0010/0011/0012，全套测试与边界回归通过。
- **M1 可追溯结果**：FEAT-0005/0006/0007。保存表格和 Run 后，数据库重开仍能定位
  固定结果与描述符，能解释本次调用的环境和文件缺失。
- **M2 可组合对象**：FEAT-0008/0009/0010。处理链保持一套 DAG，目录身份不串，
  可重建选择与不可重建历史 view 有明确区别。CatalogueObject loader 仍不在此里程碑。
- **M3 可重放研究**：FEAT-0011/0012。新进程执行同一根输入清单，逐格记录 Run，
  出错保留可恢复证据，不承诺 exactly-once。
- **M4 安装交付**：SPIKE-0001/TASK-0002。以实际 wheel/sdist 和平台证据验收。
