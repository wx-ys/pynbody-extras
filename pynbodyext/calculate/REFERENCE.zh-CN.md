# 样本表的空值与补缺

[English](REFERENCE.md) · [计算器使用指南](README.zh-CN.md) · [结果写入](store/REFERENCE.zh-CN.md)

每个样本单元分别记录测量值、错误以及可选的固定回执。单独读取 `row[label]` 得到 `None` 时，可结合下面的状态判断原因。

| 单元状态 | `row.get(label, default)` | `missing()` 与 `fill_from_store()` |
| --- | --- | --- |
| 标签不在 `row.values` 中 | 返回默认值 | 可以补缺 |
| 值为 `None` 且 `row.errors` 有对应错误 | 返回默认值 | 可以补缺，命中后清除错误 |
| 成功返回 `None` | 返回 `None` | 保留原值及已有回执 |
| 测得非空值，包括 NaN 或掩码数组 | 返回测量值 | 保留原值及已有回执 |

旧表里没有失败记录的空值保持原样，不能据此推断当时的科学含义。筛选与当前 v2 JSON 格式保留这些信息。读取固定版本可用 `store.fetch(row.refs[label])`。

需要重新计算整行时，调用 `sample.add(sim, reuse=False)`。重试失败会清除旧值和回执，先记录错误，再根据 `errors="record"` 或 `errors="raise"` 继续或抛出。这个规则也覆盖计算器收集的错误。
