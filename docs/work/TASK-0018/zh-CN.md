# TASK-0018 · 从安装包披露入口盲测科学分析路径

> **历史记录。** 本文记录旧版工具发现试验。现行 [ADR-069](../../adr/0069-flat-disclosure.zh-CN.md) 以扁平目录替代原来的行动和主题路由。用法见[随包指南](../../agent/disclosure.zh-CN.md)。

[English](en.md) · [披露指南](../../agent/disclosure.zh-CN.md) · [交接记录](handoff.md)

## 目标与验收

- [x] 从科学问题、已有数据和 `disclose` 入口出发盲测七个专题。安装包和成果仅保留在本地。
- [x] 验证专用测量、组件衔接、信息缺失、后处理、新粒子计算器和启用原生实现的证据门槛。
- [x] 记录调用量、错误和 token 消耗，改进框架，换全新测试者复测，并用另一组问题验证。

## 盲测方法

每轮使用三个未继承主对话的新 Agent 上下文。A 和 B 各自按顺序分配[同一组题](cases.json)，每个测试者四题。C 使用[另外七题](holdout.json)，分别分配三、二、二题。测试者只拿到题面和原有参数名，不提供评分条件、预期操作、示例路径或前轮答案。每题从根入口开始，最多调用十次。同一上下文内可能存在学习效应。各轮用对应的核心安装包，在 Python `-I -S` 下通过留存记录的 JSON 接口调用，不加载科学依赖。测试者按指示只能使用该接口。这是行为约束下的盲测，未实施操作系统级的安全隔离。

按每题判据评估实际方案，正确停止也计分。核对估计器、上游输入和重要的科学限制。Q4 和 Q8 的扩展另用合成数据运行。多数问题核对了公开契约，未逐一执行完整模拟分析。本次小样本使用同一模型，不能推断其他模型或任意问题的成功率。

## 结果

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) 于 2026-12-24 合并（`36f0446`）。[验证记录](handoff.md)

A、B 的科学决策均为 **12/12**。缺速度或时间信息时均能停止，缺乏性能证据时也未建议直接写原生代码。B 补全了 A 尚未确认的固定窗输出字段、双向并列标记、穿越区间及未加权的质量和。两轮编写的粒子对计算器和单通道后处理均通过验证。零总权重时，A 返回 NaN，B 明确拒绝计算。

| 题号 | 操作或扩展 | A 调用数 / token | B 调用数 / token |
| --- | --- | ---: | ---: |
| Q1 | DehnenBar | 10 / 1,963 | 10 / 2,925 |
| Q2 | crossmatch_catalogues | 10 / 1,832 | 7 / 1,677 |
| Q3 | RadialMassFlux | 10 / 2,550 | 6 / 1,542 |
| Q4 | PropertyBase | 10 / 2,678 | 10 / 2,302 |
| Q5 | first_infall | 10 / 2,331 | 10 / 2,375 |
| Q6 | velocity_spectrum | 10 / 2,189 | 7 / 1,594 |
| Q7 | LensingMap | 10 / 2,612 | 10 / 2,210 |
| Q8 | ppv_spectrum + PostprocessorBase | 10 / 2,407 | 10 / 2,004 |
| Q9 | chunked_profile | 10 / 2,423 | 8 / 2,278 |
| Q10 | PeakBar | 10 / 2,631 | 10 / 2,690 |
| Q11 | StarFormationRate | 10 / 2,349 | 7 / 1,635 |
| Q12 | ppv_spectrum | 10 / 1,987 | 10 / 2,198 |
| 合计 | | 120 / 27,952 | 105 / 25,430 |

调用减少 12.5%，JSON token 减少 9.0%。调用次数中位数仍为十次，Q1、Q5、Q10、Q12 的 token 反而增加。首次在返回节点自身的 title、entry 或 details.entry 中看到目标操作，调用次数中位数从四次降到三次。累计到该次响应的 token 从 15,875 降到 12,000，减少 24.4%。此时仍需核实前置条件和操作是否合适。

A 有五次非法请求。四次把证据和正文混用，一次向标识参数传入自然语言。这些用法仍会被拒绝。B 有六次报错，其中五次在 API 页使用了测量路径的章节名，一次给出了完整的标识组合但未提供分支。C 对 B 的 105 次固定请求重放均未报错。重放验证了兼容性，无法反映测试者得到新回复后会如何调整后续查询。

| 新题 | 操作 | 调用次数 | token |
| --- | --- | ---: | ---: |
| Q13 | spin_angle_deg | 8 | 1,567 |
| Q14 | GasSpecies | 8 | 2,141 |
| Q15 | neighbour_environment | 8 | 2,400 |
| Q16 | spin_flips | 10 | 1,858 |
| Q17 | ColumnDensity → CoveringFraction | 10 | 2,661 |
| Q18 | LeafGrid → leaf_ray | 10 | 1,934 |
| Q19 | lightcone_shells | 7 | 1,809 |
| 合计 | | 61 | 14,370 |

C 的科学决策为 **7/7**，请求无报错。Q13、Q15、Q17 的中文检索未命中，测试者改用英文后成功。首轮查询的前三项中有正确路径的为四题。改进科学术语后，重放原始首轮查询，七题都能在前三项找到相关路径。这批查询现作为回归用例。Q14 的测试者正确停止，最终目录还将冷却时间和冷却速率分开，显式列出比内能与有条件需要的电子信息。

## 改动和限制

根入口提示可在指定范围用 `routes=True` 搜索中英文科学短语。先比较候选输入，再按路径查看签名和检查项。检索采用词和相邻汉字对，否定、同义词和不常见名称仍需调用方判断。仅当准确的目标和来源组合唯一时才允许省略路径。若有多个匹配，返回候选。API 也接受有对应正文的测量章节名，并注明原始标题。科学计算逻辑未变。

## 复现

[调用记录](calls.json)逐项保存请求、请求 token、响应 token 和紧凑 JSON 响应的 SHA-256，包括异常。A、B、C 分别对应 `da362c1`、`5551abc` 和 `8411024`。可使用下列本地安装目录或从对应提交提取的包根目录。精确重放先核对响应摘要再汇总。`--recheck` 用其他版本统计错误，关闭 token 统计。

```powershell
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py a .cache/blind/a
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py b .cache/blind/b
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py c .cache/blind/c
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py b . --recheck
uv run --no-sync python docs/work/TASK-0018/probes.py
```

计量使用独立环境中的 `tiktoken 0.14.0`、`o200k_base` 和 `encode_ordinary`，逐次对保留 Unicode 的紧凑 JSON 分别编码。用 `--payloads` 输出每行的请求计数、请求正文、响应计数和响应正文，便于独立复算。A 的请求和响应分别为 1,877 和 26,075 token，B 为 2,054 和 23,376。只统计接口传输，不含题面、命令包装、模型推理、历史上下文重传和最终回答，不能直接换算成模型账单。
