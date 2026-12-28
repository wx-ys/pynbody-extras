# SPIKE-0005 · 明确逻辑快照 v1 身份的解析归属

[English](en.md) · [TASK-0004](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 待决问题

[PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) 合入了比较结果。
是否将七字段根身份的拆分集中到同一个函数，仍需维护者决定。
[快照身份识别](../../../pynbodyext/calculate/runtime/sim_identity.py)、
[样本名称](../../../pynbodyext/calculate/sample.py)和 [ORM 输入解析](../../../pynbodyext/orm/loading.py)
各自处理这一格式。下文保留三者的兼容性差异。

## 背景

运行时、SampleTable 和 ORM 都会读取逻辑快照 v1 元组。在提议共享解析逻辑前，用 `tests/test_logical_snapshot_identity.py` 和 `tests/test_sim_identity_store.py` 核对三方假设。

## 验收与验证

- [x] 对照带类型的 ID、版本、别名、错误输入及固定历史引用，列出错误边界与必须稳定的摘要。
- [x] 提取可共享的最小规则，分别记录 ValueCodec、Study 导出、坐标系回放与输出检索的校验职责。提交评审方案，保留现有存储格式。

## 建议边界

七元素的根身份由 `runtime.logical_identity.LogicalSnapshotIdentity.signature` 定义。建议将标记、字段顺序和根长度放在同一位置，获批后仅共享根字段与后缀的切分，并同时迁移三个调用方。统一强校验会改变其中两方的行为。

| 读取方 | 保留的语义 |
| --- | --- |
| `runtime.persistence.capture_input` | 部分加载的根对象需要七元素逻辑身份标记和非默认加载器，否则退回会话范围。这里不查文件。 |
| `sample._default_name` | 以 JSON 显示下标 2 至 6 的字段和可选视图后缀。短元组可能显示文件名部分 `v1`，数字时间步仍可显示，摘要错误也不阻止显示晕标签。 |
| `orm.loading.parse_input_identity` | 拒绝不完整根、空白或非字符串编号、非法修订、未规范化本地路径、未知后缀及非 16 位小写十六进制摘要。保留原始编号类型。 |
| 存储与下游 | `sim_identity_key` 区分整数、浮点、布尔和字符串，浮点正负零等价。ValueCodec 负责载荷，Study 单元核对 UUID、输入和配方，坐标系回放核对根与数量，输出检索核对版本和缓存键。 |

等价位置别名共享身份。修订或加载器变更使用新键，旧版本回执仍能访问原值。历史 JSON、行名、表结构和展示回退规则保持原样。数据库重放独立落实 ADR-006 的带类型身份约束。
