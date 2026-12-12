# SPIKE-0005 · 明确逻辑快照 v1 身份的解析归属

[English](en.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 背景

运行时、SampleTable 和 ORM 都会读取逻辑快照 v1 元组。在提议共享解析逻辑前，用 `tests/test_logical_snapshot_identity.py` 和 `tests/test_sim_identity_store.py` 核对三方假设。

## 验收与验证

- [ ] 对照带类型的 ID、版本、别名、错误输入及固定历史引用，列出错误边界与必须稳定的摘要。
- [ ] 提取可共享的最小规则，分别记录 ValueCodec、Study 导出、坐标系回放与输出检索的校验职责。提交评审方案，保留现有存储格式。
