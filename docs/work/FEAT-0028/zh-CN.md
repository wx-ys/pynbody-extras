# FEAT-0028 · 用 Study 测量 SubLink 主分支与分批目录样本

[English](en.md) · [Study](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0018/zh-CN.md) · [SubLink](../FEAT-0027/zh-CN.md)

## 目标

沿主分支或在大目录中测量同一组性质，保留完整样本。沿用 Study 的执行流程、缓存地址、单位与固定结果引用。

## 验收标准

- [x] 接受已注册的计算器、完整签名和自包含可读键。查看已有结果无需构造计算器或读取粒子。
- [x] 按 FirstProgenitorID 追溯。即使目录未绑定、子晕未登记或成员未知也保留实际节点，区分这三种原因、尚无测量与测得零值。
- [x] 可用对象沿用普通 Study 的精确输入规则。复用命中的版本，仅计算剩余可用单元格。
- [x] 对目录及迭代器按批取数。保留原顺序，在每批中验证精确身份。首次迭代时固定计算列。
- [x] 每轮预检仅解析一次精确输入，按计算列和需要加载的不同根快照检查元数据。执行时仍复核实际输入和计算器。

## 范围

不补造相邻快照、红移、时间间隔或粒子选集。无共享的可变快照、分布式调度或跨批次的全局事务。

## 结果

[ADR-027](../../adr/0027-study-timeline-and-batches.md) 记录用户确认的可选时间轴。[可运行示例](../../../examples/follow_branch.py) 演示沿主分支及按目录批次分析。详见[验证记录](handoff.md)。

示例测得两端质量分别为 6 和 3 个太阳质量，中间未绑定目录的快照仍保留在时间轴上。各批次列定义保持一致。真实 TNG 成员核对见 [TASK-0006](../TASK-0006/zh-CN.md)。

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [三平台验证](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
