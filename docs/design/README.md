# Design entry point / 设计入口

[Architecture and ownership / 架构与状态归属](architecture.md) · [ADR-029 / 实现归属与依赖检查](../adr/0029-implementation-ownership.md) · [Review queue](../work/TASK-0004/en.md) · [待审任务](../work/TASK-0004/zh-CN.md)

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
Implementation is authorized and tracked in FEAT-0013–0017.
[User guide / 使用指南](../database.zh-CN.md). / 已授权实施，详见工作项与使用指南。

**Integration update / 集成更新 — 2026-11-09:** All authorized increments are now merged; work items are done. See the [integration record](integration-2026-11-09.md) for actual PRs and verification. Earlier local-only statements below describe the recorded pre-integration checkpoint.

Current review baseline: `5df15dd`, 2026-11-09.

- [Updated V1 design / 更新后的 V1 设计](v1-2026-11-09.md)
- [Implementation review / 实现审查](review-2026-11-09.md)
- [Sequential task handoff / 逐项实施入口](implementation-roadmap.md)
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
