# 科学分析与贡献指南

[English](README.md) · [包导航](../pynbodyext/README.zh-CN.md) · [可运行示例](../examples/README.zh-CN.md) · [设计](design/README.zh-CN.md) · [工作项](#工作项与交接)

[离线查找工具](agent/disclosure.zh-CN.md) · [用智能体规划分析](agent/README.zh-CN.md) · [科学文档字符串](agent/docstrings.zh-CN.md) · [公开 API 审计](agent/audit.zh-CN.md)

## 按分析问题查找示例

| 分析对象 | 指南 |
| --- | --- |
| 初次测量 | [在内存中创建三颗恒星](../README.zh-CN.md#第一次分箱) · [球壳流率、形态、剖面和 SPH 图](particle_recipes.zh-CN.md) |
| 快照输入 | [读取 AREPO 区域](arepo.zh-CN.md) · [选择粒子](../pynbodyext/filters/README.zh-CN.md) · [选定坐标系](../pynbodyext/transforms/README.zh-CN.md) |
| 星系结构与演化 | [自旋、束缚能与径向输运](galaxy_diagnostics.zh-CN.md) · [盘稳定性、棒模与空间场](fields_and_dynamics.zh-CN.md) |
| 测试粒子动力学 | [重建引力势、积分轨道与解读频率图](orbits.zh-CN.md) |
| 角动量 | [分解引力矩，检验角动量交换、输运与时间积分](torque.zh-CN.md) |
| 相空间混合 | [估计六维密度与按粒子 ID 追踪超额质量](phase_space.zh-CN.md) |
| 恒星形成与气体 | [恒星形成与反馈](formation_and_feedback.zh-CN.md) · [热气体与粒子演化史](gas_and_histories.zh-CN.md) · [云团稳定性与曲面输运](gas_dynamics.zh-CN.md) |
| 气体化学 | [电离、自屏蔽、分子与冷却](thermochemistry.zh-CN.md) |
| 观测量 | [星系环境与光谱](environments_and_spectra.zh-CN.md) · [投影信号、流动与条件统计](observations_and_flows.zh-CN.md) |
| 大尺度结构 | [宇宙网分类、潮汐各向异性与自旋对齐](cosmic_web.zh-CN.md) |
| 丝状结构 | [提取骨架、匹配示踪物、测量剖面和输运](filaments.zh-CN.md) |
| 暗晕外围 | [密度最陡斜率、首次远心点与粒子分解](splashback.zh-CN.md) |
| 模拟成像 | [光学薄 X 射线地图](xray_maps.zh-CN.md) · [拟合椭圆等光度线](isophotes.zh-CN.md) · [测量速度场椭圆](kinemetry.zh-CN.md) · [用多面板比较观测](observation_panels.zh-CN.md) |
| 气体可视化 | [统一相机投影与有序体渲染](volume_rendering.zh-CN.md) |
| 粒子相机 | [RGB、分块读取与远程交互](particle_rendering.zh-CN.md) · [大规模预览](particle_scaling.zh-CN.md) · [有限 SPH 视线](sph_cameras.zh-CN.md) · [运动、相机组与逐帧输出](particle_motion.zh-CN.md) |
| 绘图配色 | [物理量选色、项目配置与来源](plot_colors.zh-CN.md) |
| 矢量场 | [相机分量](vector_views.zh-CN.md) · [线积分卷积](line_integral_convolution.zh-CN.md) |
| 交互观测 | [相机控制与回放](interactive_observations.zh-CN.md) · [SPH 抽样](particle_previews.zh-CN.md) · [阈值表面](threshold_surfaces.zh-CN.md) · [GPU 预览](preview_effects.zh-CN.md) |
| 星气联合渲染 | [单元内梯度、星光衰减与多快照演化](evolving_volumes.zh-CN.md) |
| 恒星测光 | [单元质量守恒、恒星族合成和尘埃消光](conservative_starlight.zh-CN.md) |
| 目录与大体积数据 | [星系样本](galaxy_populations.zh-CN.md) · [粒子和目录测量](simulation_measurements.zh-CN.md) · [分块剖面、网格与光锥](grids_and_lightcones.zh-CN.md) |
| 保存的结果 | [数据库、粒子选择和研究](database.zh-CN.md) · [结果存储与重放](../pynbodyext/calculate/store/README.zh-CN.md) |

## 工作项与交接

这个目录用于记录跨设备、跨会话、跨 agent 的工作。新的开发者或 agent 应该能
只读仓库就接手任务，而不需要翻聊天记录。

从[待办任务](work/INDEX.md)查看未完成事项，从[设计索引](design/README.zh-CN.md)查阅现行决策和历史提案。
索引隐藏 `done` 和 `archived`。保留期内可在[工作目录](work/)按编号找到完整记录，
归档后从[月度历史](history/README.zh-CN.md)查阅。所有编号都继续保留。

## 每个工作项的三类记录

| 记录 | 文件 | 作用 |
| --- | --- | --- |
| 状态 | `meta.json` | 机器可读的身份和状态；`id`、`type`、`status`、`owner`、`issue` 的唯一来源。 |
| 规格 | `en.md` / `zh-CN.md` | 稳定的需求描述，中英文使用相同章节。 |
| 交接 | `handoff.md` | 追加式操作日志：做了什么、下一步、命令、阻塞。 |

## 目录结构

```text
docs/work/
  INDEX.md                 # 自动生成的双语总表
  _template/
    meta.json
    en.md
    zh-CN.md
    handoff.md
  BUG-0001/
    meta.json
    en.md
    zh-CN.md
    handoff.md
```

ID 全局递增、永不复用：`REQ-*`、`FEAT-*`、`BUG-*`、`TASK-*`、`SPIKE-*`。
目录名就是 ID，标题放在 `meta.json`，这样改标题不会改变路径。

## 创建工作项

```bash
make work-item TYPE=bug \
  TITLE_EN="Short English title" \
  TITLE_ZH="简短中文标题"
```

然后填写中英文正文和验收标准。新工作项默认是 `draft`。

## 状态机

```text
draft -> ready -> in-progress -> review -> done
                    |  ^
                    v  |
                  blocked
```

| 状态 | 含义 |
| --- | --- |
| `draft` | 想法，待评估或补充。 |
| `ready` | 验收标准和测试计划已完整，agent 可以开始。 |
| `in-progress` | 正在处理。 |
| `blocked` | 等待外部决定或依赖。 |
| `review` | PR 已开。 |
| `done` | 已合并并验证。 |
| `archived` | 不再相关。 |

状态只写在 `meta.json`，不要在中英文正文里重复。

## 工作流

1. 创建或关联 GitHub issue，把编号写进 `meta.json.issue`。
2. 创建工作项，填写中英文两份文件。
3. bug 要先复现，记录实际行为和期望行为。
4. 先写失败测试，再改实现。
5. 做最小修复并运行 `make check`。涉及数据路径、原生代码或公开行为时还要运行 `make test-all`。
   改动随包指南后，先执行 `uv run --no-sync python scripts/refresh_disclosure.py`，再检查工具目录。
6. 把 `status` 改成 `review`，追加 `handoff.md`，开 PR。
7. 同一个 PR 里同时更新中英文。

## 完成与归档

1. 把 `meta.json.status` 改成 `done`，填写 `completed`、`resolution` 和 `pr`。
2. 在中英文正文里增加 `结果` / `Outcome` 一节，并勾选全部验收标准。
3. 在 `handoff.md` 追加最终记录，写清验证证据。
4. 提交完成后的工作项（**Commit A**）。归档前它必须已经存在于该 commit。
5. 让它继续留在 `docs/work/`，直到下一个 release 或 30 天，方便复查或重新打开。
6. 检查哪些文档链接到该目录。历史引用指向 Commit A，现行说明指向仍在维护的指南。
   脚本检查提交状态和日期格式，执行前需自行核对保留期。

   ```bash
   make archive-item ID=BUG-0001
   ```

   命令会向 `docs/history/YYYY-MM.md` 和
   `docs/history/YYYY-MM.zh-CN.md` 各追加一行，指向 Commit A，然后删除工作项
   目录并重新生成 `docs/work/INDEX.md`。
7. 审核并提交 history 行和删除操作（**Commit B**）。

History 必须指向 Commit A，因为 Commit B 里工作项文件已经不存在。ID 永不复用：
重新打开的事项使用新 ID，并在 `related` 里引用旧 ID。

## 交接协议

每次追加新的一节，不要改写历史：

```markdown
## 2026-10-20 14:30 +08:00 — agent-name @ device

- State: in-progress
- Done: ...
- Next: ...
- Commands: ...
- Failing test: ...
- Blockers: ...
- Files: ...
- Env: Python ... / uv ... / pynbody ...
```

字段名保持英文，方便工具解析；正文可以用中文或英文。不要在 handoff 里写
token、绝对家目录路径或机器专属凭据。

## 双语约定

- 默认指南和代码介绍使用英文，中文使用同目录下的 `*.zh-CN.md`。每对文档相互链接，跨目录时优先链接同一语言的页面。
- `README` 说明用途和入口，`AGENTS` 说明维护边界和测试，`REFERENCE` 记录行为契约，`MIGRATION` 说明迁移路径。
- 工作项沿用 `en.md` 与 `zh-CN.md`。生成的索引、已记录的决策与交接日志保留原格式。
- 代码标识符、API 名称、命令在两种语言里都保持英文。
- `en.md` 和 `zh-CN.md` 必须在同一次修改中一起更新。
- `docs-check` 检查配对、ID、状态和索引是否最新；它无法判断翻译质量。
- 需求变化时，先同时更新中英文验收标准，再改实现。

## 常用命令

```bash
make work-item TYPE=bug TITLE_EN="..." TITLE_ZH="..."
make docs-index     # 重新生成 docs/work/INDEX.md
make docs-check     # 检查配对、元数据和索引
make archive-item ID=BUG-0001
```
