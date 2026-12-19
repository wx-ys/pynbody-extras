# Architecture and ownership / 架构与状态归属

2026-12-20 · [模块导航](../../pynbodyext/README.md) · [ADR-032](../adr/0032-flat-packages-and-sql-backends.md) · [ADR-029](../adr/0029-implementation-ownership.md) · [ADR-031](../adr/0031-replay-and-display-boundaries.md) · [Contracts / 契约](../../CONTEXT.md)

从一个科学问题进入代码库。要复现一张图，先固定输入身份、计算定义、结果版本和输出路径，再选择绘图样式。要重新测量，先确认粒子成员和坐标系，再由原有执行器运行。查询目录、摘要与拓扑时无需加载粒子。

## Dependency graph / 依赖图

Arrows indicate direct code dependencies. The two dashed arrows are lazy public exports. Use the executable graph for every individual edge.

```mermaid
flowchart TD
    Root["pynbodyext"] --> Log["log"]
    Root -.-> DB["Database"]
    Root -.-> Study["StudyTable"]
    DB --> ORM["ORM"]
    DB --> SQL["sql"]
    ORM --> SQL
    SQL --> Store
    DB --> Study
    DB --> Runtime["Runtime"]
    DB --> Store["ResultStore"]
    DB --> Tree["SubLink"]
    ORM --> Runtime
    ORM --> Store
    Study --> Store
    Runtime --> Store
    Store --> Sig["Result and signature"]
```

计算器由 EvalEngine 执行。分箱需要画图时才引入图像层。

```mermaid
flowchart TD
    Science["filters, properties, transforms"] --> API["calculate"]
    API --> Nodes["Nodes"]
    API --> Bins["Bins"]
    Bins --> Nodes
    Bins --> Image["plot.image"]
    Bins --> Gravity["gravity"]
    Nodes --> Runtime["Runtime"]
    Gravity --> Native["_native"]
    Bins --> Native
```

在仓库根运行以下命令即可重建完整邻接表。输出包含包外导入，循环分析仅计入扫描范围内的 Python 源模块。清单由代码生成，无需另行同步。

```bash
python tests/import_graph.py
python tests/import_graph.py --eager
python tests/import_graph.py --cycles
python tests/import_graph.py --eager --cycles
```

| Scan / 统计口径 | Python modules | Unique internal edges | Cyclic groups |
| --- | ---: | ---: | ---: |
| Startup / 启动时可执行的导入 | 161 | 514 | 0 |
| Including function bodies / 包括函数内导入 | 161 | 606 | 6 |

[包边界测试](../../tests/test_package_layers_contract.py)限定科学包、SQL、ORM 和 Database 之间的依赖方向，逐条核对 6 组延迟循环内的 78 条有向边。[计算器边界测试](../../tests/test_layering_contract.py)维护计算框架内部顺序。相较于 `0f48836`，执行入口迁入 `calculate/runtime/engine.py`，Study 和 Database 共享 `database/_receipts.py`，消除了两组循环。剩余循环分布在 bins、nodes、result 两组、database 对象查询和 plot.image。拆除循环时同步缩减测试清单。

The scanner resolves explicit Python imports, named children, the two known lazy names and ordinary `TYPE_CHECKING` guards. It conservatively scans both branches of unknown conditions. Dynamic attribute access, plugin callbacks, implicit package initialization and native symbol resolution need runtime tests. Cross-check imports in a fresh interpreter and both installations.

## Parallel development / 并行开发

Choose the owner below and give each worktree a distinct scope. Keep patches touching the same source file sequential. Check the work-item ID against the target branch before integrating. Rebuild the index from metadata after merging records. The allocator sees only its own checkout.

以表中职责划分工作，而非按代码行数切分。一个工作树只安排一名写入者更新同一文件。合并时先核对目标分支的任务编号，再从元数据重新生成索引。不同 worktree 之间没有共享编号锁。

| Change / 变更 | Write scope / 写入范围 | Check first / 优先验证 |
| --- | --- | --- |
| Run identity and historical replay / 运行身份与回放 | `database/database.py`, `models.py`, `result_queries.py` | `test_selection_reads.py`, `test_study_receipt_reads.py`, `test_database_result_queries.py` |
| Query sizes / 查询规模 | `database/_query_batch.py` and the specific SQL caller | `test_database_bind_limits.py` |
| Notebook or image / 卡片或图像 | `calculate/display.py` or `plot/image/` | `test_display_styles.py` or `test_plot_image_bins.py`, `test_plot_image_logscale.py`, `test_plot_image_compose.py` |
| Parameter lifecycle / 参数生命周期 | `nodes/runtime_base.py` and role hooks | `test_calculate_params.py`, `test_pipeline_branch_scopes.py` |
| Work queue / 任务管理 | `scripts/work_items.py`, command, work-item records | `test_docs_work_items.py`, `python scripts/check_docs.py` |

## Change map / 修改入口

Paths in the calculator rows are relative to `pynbodyext/calculate`. For parallel work, choose one row as the owner of a rule. Coordinate changes to shared signatures, database schemas and facade exports before splitting work.

| Concept / 业务概念 | Authority and interface / 权威实现与接口 | Boundary and tests / 边界与测试 |
| --- | --- | --- |
| 科学算法与组合 | `filters/filt.py` 使用 `calculate`，`properties/` 和 `transforms/` 使用公开入口 `pynbodyext.calculate`。Pipeline 组合节点 | 静态值/依赖交给 `params/`。运行交给 `nodes/` 和 `runtime/engine.py`。`test_calculate_contract.py` |
| 配方与回放 | `result/signature.py` 产生 CalculatorSignature，`interfaces.py` 注册类型，`nodes/serde.py` 编解码节点，`nodes/recipes.py` 检查可重建性 | 名称只用于展示。持久键使用全哈希。`test_signature_roundtrip.py`、`test_readable_keys.py` |
| 运行、作用域、观测 | `runtime/options.py`、`engine.py`、`scopes.py`、`transform_scope.py` 与 `selection_observations.py` | EvalEngine 拥有执行和回滚，diagnostics 观察过程。跨输出借用数组、异常恢复见 ADR-022/023 |
| 分箱与 SPH | `bins/axes.py`、`geometry.py`、`query.py`、`_query_engines.py`、`_query_cache.py`、`archive.py` | 实时查询和固定 SavedBins 有不同生命周期。`_pynbody_render.py` 隔离上游私有接口。`test_saved_bins.py` |
| 身份、版本、载荷 | `runtime/logical_identity.py`、`runtime/persistence.py`、`store/identity.py`、`store/base.py`、`store/codec.py` | 地址、粒子序列摘要、版本和数值表示各自独立。`store/external.py` 只引用文件。`test_sim_identity_store.py` |
| 连接与 SQL 方言 | [sql](../../pynbodyext/sql/README.md) 中的 SQLBackend 负责读快照、登记事务、参数上限和冲突处理。SQLAlchemyResultStore 持有版本表与当前指针 | `test_sql_backends.py`、`test_sql_workflows.py`、`test_sqlite_initialization.py` |
| 关系与执行凭据 | `orm/models.py`、`repository.py`、`loading.py`、`selections.py`、`environment.py` | AnalysisRepository 管理事务和绑定。Run 记录调用，ResultLink 指向固定版本。`test_orm_associations.py`、`test_orm_selections.py` |
| 保存与读取 | `database/database.py` 协调 `cc.run`、`res.save`、`db.fetch`、`db.recover`，`objects.py` 管理句柄与集合 | 两种后端的元数据和载荷均独立提交。恢复须持有精确回执。`test_database.py`、`test_database_member_recovery.py` |
| 目录、成员、检索 | `catalogues.py`、`members.py`、`member_storage.py`、`selection_frames.py`、`recipe_queries.py`、`result_queries.py` | 区分目录对象、成员集合、观测来源、实际使用和声明。`test_database_catalogues.py`、`test_database_result_queries.py` |
| 统计与时间轴 | `sublink.py` 校验指针，`_sublink_io.py` 读 HDF5，`database/trees.py` 绑定版本，`database/study.py` 调度，`calculate/study/` 定义和导出 | 缺测点保留时间轴，无计算单元。`test_branch_study.py`、`test_study_batches.py` |
| 展示与图像 | `display.py` 和 `display.css` 负责卡片，`plot/image/data.py` 负责 ImageData，`_arrays.py` 负责像素方向，`display.py` 负责画图 | 图像层只在类型注解中引用分箱。平滑、PSF、噪声、合成和自适应分箱各自保有科学语义。`test_plot_image_bins.py` |
| 引力与原生扩展 | `gravity/pyn_gravity.py` 适配单位和快照，`gravity/base.py` 分派，`cpp/bindings/module.cpp` 连接 `cpp/gravity` 和 `cpp/image` | 直接求和、树近似和 SPH scatter 是不同算法。`test_pyn_gravity.py`、`cpp/gravity/tests/test_core.cpp` |
| 配置、依赖与工具 | `log.py`、`util/deps.py`、`util/_type.py`，根 `pyproject.toml`、`setup.py`、`scripts/` | 版本由包根维护，full 元数据由同步脚本生成。工作项规则由 `scripts/work_items.py` 维护。`test_installation_contract.py`、`test_docs_work_items.py` |

### Review shortcuts / 第二轮复核入口

- 在调用方事务内回放输入时，使用 `AnalysisRepository._get_input_in` 加载身份层级。需要脱离会话使用位置列表时，使用 `get_input`。校验顺序与回滚用例见 [test_selection_reads.py](../../tests/test_selection_reads.py)。
- 目录默认项由 `Catalogues._default` 选择。登记和重放共享 `_keys_match_membership`，各自保留格式检查和报错。原始编号、重复编号、修订字节与实时读取见 [test_database_catalogues.py](../../tests/test_database_catalogues.py)。
- 分箱求解器可修改自己的输入。权重隔离与像素顺序见 [test_plot_image_adaptive.py](../../tests/test_plot_image_adaptive.py)。拼图权重的形状、互补关系和通道广播见 [test_plot_image_compose.py](../../tests/test_plot_image_compose.py)。

## State lifetime / 状态的生命周期

| Lifetime | Owner / 持有者 | Invalidated or released / 刷新与释放 |
| --- | --- | --- |
| 进程 | 类型和注解注册表、ImageData 操作注册、日志样式与颜色、原生加载探测 | 插件在注册点接入。测试隔离全局配置；缺库与二进制损坏分开处理 |
| 上下文 | `DATABASE_CONTEXT`、显示样式、运行时和诊断栈、待保存操作、粒子缓存 | ContextVar 按作用域复原。不要把同一可变快照交给并发任务 |
| 一次执行 | EvalEngine、节点依赖缓存、坐标变换和 Result 树 | 执行完毕按恢复策略清理。恢复失败会阻止继续运行其他分支 |
| 活网格 | Bin 查询缓存、父选择路径与派生字段 | 改变测度时清理相关项。修改粒子后重算，SavedBins 不再访问粒子 |
| 一次数据库操作 | 已校验 SelectionSpec、输入集合行、目录绑定、预取关系 | 仅在当前读取内复用。新请求和独立事务重新验证，句柄仅保留必要身份 |
| 一次结果检索中的单个回执 | `ResultDiscovery._query` 仅保存完全相同的坐标系 JSON 对本次条件的匹配布尔值 | 换版本、换查询即丢弃，不保存已展开的粒子列表 |
| 一次拼图绘制 | `imshow_compose` 为每层解析具名 norm，图层与对应色条共享实例 | 下一次绘制重新创建。显式传入的实例仍由调用者持有 |
| 数据库实例 | ORM 绑定、数据库引擎、当前目录适配器、进程内 Study 绑定 | 重开后重新绑定。`db.particle_cache()` 仅串行保留一个根，按字段隔离，退出释放 |
| 持久数据 | ORM 身份和关联、ResultStore 固定版本与当前指针、Study 定义和导出引用 | refresh 推进当前指针；旧回执仍可追溯。位置、修订与粒子成员分别校验 |

## Operations and trust / 运维和信任边界

- Python library with notebook and matplotlib output and optional local or server SQL storage. No HTTP service, account system, frontend framework or network retry layer. Read-only database access, input ownership, database UUIDs and explicit loader registration constrain local operations. Recipe reconstruction and custom loaders require trusted project code.
- SQLAlchemy 仅由 sql、orm、database 直接导入。PostgreSQL 的 psycopg 3 驱动通过 `postgres` 扩展安装。pandas 和 PowerBin 只在调用时导入。安装完整环境时同样检查这些约束。显式导入图不覆盖字符串驱动的插件加载。
- `manual`、`auto`、`refresh` 由 Database 协调。发生写入确认异常时保留原始原因及回执，使用显式恢复。失败的加载不进入缓存。`Run`、结果摘要、trace/perf 和进程日志分别回答调用、数据内容、执行过程与本地输出问题。
- `PYNBODYEXT_OPENMP` 与 `LIBOMP_PREFIX` 控制原生构建。`OMP_NUM_THREADS`、`MPLBACKEND`、`PYTHONUTF8` 是运行测试的环境设置。SQLAlchemy、psycopg、PowerBin 与 pandas 分属不同可选能力。`uv.lock` 固定工作区依赖，禁止将本机路径或凭据写入结果配方。
- 按模块跑定向用例，合并前执行 `make check`。数据或公共行为变更另跑 `make test-all`，原生实现另跑 `make cpp-test`。`benchmarks/` 与 ASV 负责性能趋势，查询次数和数值等价性由回归测试保障。GitHub Actions 的非数据 pytest 步骤覆盖这些架构检查。
