# Design entry point / 设计入口

## Suggested order / 建议顺序

[Open work / 待办任务](../work/INDEX.md) · [History / 历史记录](../history/README.zh-CN.md)

Review the local changes and decide the two core proposals separately. Check a known TNG50 branch before interpreting a new timeline.

先复核本轮改动，再分别决定两项核心提案。解释新时间轴之前，先对照一棵已知的 TNG50 子树。

| Priority | Work item / 工作项 | Review focus / 复核重点 |
| --- | --- | --- |
| Review | [TASK-0007](../work/TASK-0007/zh-CN.md) · [ADR-031](../adr/0031-replay-and-display-boundaries.md) | Verify typed receipts, SQLite limits, notebook dispatch and image orientation. 核对带类型回执、SQLite 参数上限、卡片分发与图像方向。 |
| Science | [TASK-0006](../work/TASK-0006/zh-CN.md) · TNG50 | Validate a real main branch before interpreting results. 选一棵已知子树，逐点核对主分支、缺测原因和固定版本。 |
| P2 | [SPIKE-0004](../work/SPIKE-0004/zh-CN.md) · [TASK-0005](../work/TASK-0005/zh-CN.md) · [SPIKE-0005](../work/SPIKE-0005/zh-CN.md) | Review the proposed runtime split and identity layout separately from the local HTML change. 运行时循环拆分和身份字段切分需分别决策。HTML 分发已在原模块内收敛，待评审。 |

## Prior results / 既有结果

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) passed on Windows, Ubuntu and macOS. Recheck earlier [gas measurements](../work/BUG-0019/en.md) and [nondefault gravity runs](../work/BUG-0018/en.md) before reuse. The [linear color limits](../work/BUG-0020/en.md) and [catalogue retry policy](../work/SPIKE-0003/en.md) are also verified.

PR #63 已通过三平台验证。复用历史结果前，先核对[气体字段](../work/BUG-0019/zh-CN.md)与[非默认引力参数](../work/BUG-0018/zh-CN.md)。[线性色限](../work/BUG-0020/zh-CN.md)与[目录写入重试](../work/SPIKE-0003/zh-CN.md)已验证。

## Implementation references / 实现依据

[Architecture and ownership / 架构与状态归属](architecture.md) · [ADR-029 / 实现归属与依赖检查](../adr/0029-implementation-ownership.md) · [Review evidence](../work/TASK-0004/en.md) · [复核记录](../work/TASK-0004/zh-CN.md)

[Calculation, persistence and discovery](calculator-data-2026-12-12.md) · [计算、存储和查询](calculator-data-2026-12-12.zh-CN.md) · [SubLink](../adr/0026-particle-overlap-and-sublink.md) · [Study timelines and batches / 时间轴和批量分析](../adr/0027-study-timeline-and-batches.md)

Particle membership and result discovery follow the reviewed November 19 design and its six acceptance stages. [English design](database-member-queries-2026-11-19.md) · [中文设计](database-member-queries-2026-11-19.zh-CN.md) · [实施计划与验收](2026-11-19-pipeline-membership-and-result-queries-plan.zh-CN.md)

**Database studies design review / 数据库研究设计评审 — 2026-11-16:**
[中文](database-study-2026-11-16.zh-CN.md) ·
[English](database-study-2026-11-16.md) ·
[ADR-021 (accepted / 已批准)](../adr/0021-database-studies-and-detached-tables.md) ·
[SPIKE-0002](../work/SPIKE-0002/en.md).
Reviews single/batch reuse, failure versus old values, and independent reopening.
Implementation and verification / 实施与验证：[FEAT-0018](../work/FEAT-0018/en.md).

**Database UX proposal / 数据库使用体验提案 — 2026-11-14:**
[中文](database-ux-2026-11-14.zh-CN.md) ·
[English](database-ux-2026-11-14.md) ·
[ADR-020 (accepted / 已接受)](../adr/0020-database-user-interface.md).
PR #55 delivered FEAT-0013–0017.
[User guide / 使用指南](../database.zh-CN.md). / PR #55 已合并，详见使用指南。

**Integration update / 集成更新 — 2026-11-09:** All authorized increments are now merged; work items are done. See the [integration record](integration-2026-11-09.md) for actual PRs and verification. Earlier local-only statements below describe the recorded pre-integration checkpoint.

Historical V1 review baseline: `5df15dd`, 2026-11-09.

- [Updated V1 design / 更新后的 V1 设计](v1-2026-11-09.md)
- [Implementation review / 实现审查](review-2026-11-09.md)
- [Original V1 plan / V1 历史计划](implementation-roadmap.md)
- [Established decision register / 既有决策索引](decisions.md)
- [Implementation contract review / 后续接口确认](implementation-approval.md)
- [Full/lightweight packaging proposal / 完整与轻量发行提案](packaging-decision.md)
- [Observed installation matrix / 实际安装矩阵](installation-matrix.md)
- [Local delivery review / 本地交付审查](local-delivery-review-2026-11-09.md)

2026-11-09 local implementation update: BUG-0010–0012 and FEAT-0005–0012 are
implemented, verified and independently reviewed; no commit or merge is claimed.
The user explicitly approved all eight feature contracts and packaging
names/ownership; accepted ADR-011–019 record the decisions. FEAT-0010 additionally
records the approved root-family-block ordering restriction. TASK-0002 implements
the core/full split; its actual installation results and final source checks are
in the matrix and work-item handoff. Each increment retains red/green evidence.
The dated review retains its original baseline findings.

`CONTEXT.md` describes implemented contracts. The design distinguishes those
contracts from proposed additions; a proposal is not an accepted architecture
decision. Work-item status lives in `docs/work/*/meta.json`.

本目录是此次审阅整理出的、可随仓库交接的设计版本。来源包括本地 V1 文档
《pynbody-ext 设计与开发文档》§21–22.7、`.develop_notes/requirements_vision.md`、
现有 ADR、源码和测试。外部 V1 原稿保留；其早期实现差距应以此次源码核验为准。
2026-10-22 的 Workspace/Artifact 整体重建方案是历史方案，不是本轮实施指令。
