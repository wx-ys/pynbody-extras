# 架构与状态归属

[English](architecture.md) · [设计记录](README.zh-CN.md) · [包导航](../../pynbodyext/README.zh-CN.md) · [契约](../../CONTEXT.zh-CN.md)

复现一张图时，先固定输入身份、计算器签名、结果版本和输出路径，再选择绘图样式。
重新测量时，先确认粒子成员和坐标系，再由 `EvalEngine` 执行计算器。
浏览目录元数据、结果摘要与树拓扑时无需加载粒子。

[可视化入口](../../pynbodyext/viz/README.zh-CN.md) 组装数组、体测量与已有 Calculator
节点。观测 Post 负责参与签名的请求，数据库在结果摘要中保存简要的场描述。
可选的 HDF5 编解码器在存储边界管理文件访问。
见 [ADR-045](../adr/0045-visualization-and-field-storage.md)。

## 依赖图

以下两图按子系统汇总主要的直接导入，箭头从调用方指向依赖方。
虚线标出根包的三个延迟导出和唯一的延迟绘图适配器。第二张图包含函数内导入。
[ADR-056](../adr/0056-simulation-imaging-and-figures.zh-CN.md) 将数值成像和 Matplotlib 分开。
标量观测流程只在请求绘图时才由 `viz` 加载绘图层。

```mermaid
flowchart TD
    Root["pynbodyext"] --> Log["log"]
    Root -.-> DB["Database"]
    Root -.-> Study["StudyTable"]
    Root -.-> Disclosure["disclose"]
    DB --> ORM["ORM"]
    DB --> SQL["sql"]
    ORM --> SQL
    SQL --> Store["ResultStore"]
    DB --> Study
    DB --> Runtime["Runtime"]
    DB --> Store
    DB --> Tree["SubLink"]
    ORM --> Runtime
    ORM --> Store
    Study --> Store
    Runtime --> Store
    Store --> Sig["Result and signature"]
```

```mermaid
flowchart TD
    Transforms["transforms"] --> API["calculate"]
    API --> Routes["_routes"]
    Properties["properties"] --> Routes
    Filters["filters"] --> Nodes["calculate.nodes"]
    Extensions["extensions"] --> Nodes
    Extensions --> Bins["calculate.bins"]
    Bins --> Assembly["_assembly"]
    Assembly --> Wiring["_wiring"]
    Assembly --> Routes
    Bins --> Nodes
    Bins --> Image["imaging.image"]
    Bins --> Volume["imaging.volume"]
    Viz["viz"] --> Bins
    Viz --> Panels["plot.panels"]
    Panels --> Drawing["plot.image"]
    Drawing --> Image
    Image --> Display["imaging._display"]
    Display -.-> Adapter["plot._adapters"]
    Adapter --> Drawing
    Bins --> Gravity["gravity"]
    Nodes --> Runtime["Runtime"]
    Gravity --> Native["_native"]
    Bins --> Kernels["kernels"]
    Kernels --> Native
```

在仓库根目录运行[导入扫描器](../../tests/import_graph.py)，即可查看当前的邻接表和循环组。
默认扫描函数体，`--eager` 排除函数内导入。
邻接表包含外部依赖，循环分析仅计入扫描范围内的 Python 源模块。

```sh
python tests/import_graph.py
python tests/import_graph.py --eager
python tests/import_graph.py --cycles
python tests/import_graph.py --eager --cycles
python -m pytest tests/test_package_layers_contract.py tests/test_layering_contract.py tests/test_flat_packages.py
```

[包边界测试](../../tests/test_package_layers_contract.py)要求启动导入无环，并逐条核对延迟循环中的有向边。
拆除循环时同步缩减测试清单。[计算器分层测试](../../tests/test_layering_contract.py)对框架内部顺序有更严格的约束。
扫描器解析具名子模块、根包延迟导出的名称和常规 `TYPE_CHECKING` 条件。
条件未知时扫描两个分支。动态导入、插件回调、隐式包初始化与原生符号解析仍须在轻量版和完整版的独立解释器中验证。

[ADR-029](../adr/0029-implementation-ownership.md) 记录了模块职责的划分依据。
[ADR-031](../adr/0031-replay-and-display-boundaries.md) 规定了回放和展示边界。
[ADR-032](../adr/0032-flat-packages-and-sql-backends.md) 将执行入口移入 `calculate/runtime/engine.py`，
让 Study 和 Database 共用 `database/_receipts.py`，消除了 `0f48836` 中的两组循环。

[结果查询](../../pynbodyext/calculate/result/query.py)遍历传入的图，模型负责登记运行时解析类型注解所需的名称。
存储签名与标签共用[值编码](../../pynbodyext/calculate/result/_encoding.py)。
实时标签直接读取计算器类。即使当前环境缺少原来的类，已保存的配方仍能显示显式参数。
见[结果边界测试](../../tests/test_result_boundaries.py)。

[ADR-079](../adr/0079-local-contracts.zh-CN.md) 将输入集合构造交给 Database。成员和结果共用匹配逻辑，存储消费固定的生产者地址。
用 `python tests/import_graph.py --private-base origin/main` 比较变更文件的跨包私有符号和私有模块依赖。
检查覆盖局部导入和模块别名，保留已有边及显式的包内共享契约。动态调用与实例属性需核对[定位结果](../agent/locate.zh-CN.md)和集成测试。

## 按变更定位实现和测试

包内路径相对于 `pynbodyext/`，构建、原生代码与脚本路径相对于仓库根目录。
测试链接指向对应的 pytest 文件。

| 变更 | 源文件 | 优先测试 |
| --- | --- | --- |
| 读取粒子并推导气体字段 | [snapshots/](../../pynbodyext/snapshots/README.zh-CN.md)、[边界与审查](../adr/0080-snapshot-boundary.zh-CN.md) | [原生读取](../../tests/test_arepo_snapshot.py)、[派生字段](../../tests/test_snapshot_fields.py) |
| 定义粒子测量或归约 | [extensions/properties/](../../pynbodyext/extensions/properties/)、[extensions/postprocessors/](../../pynbodyext/extensions/postprocessors/)、[公开导出](../../pynbodyext/properties/) | [property_providers](../../tests/test_property_providers.py) |
| 选择粒子与变换坐标系 | [filters/filt.py](../../pynbodyext/filters/filt.py)、[transforms/](../../pynbodyext/transforms/)、[calculate/nodes/pipeline.py](../../pynbodyext/calculate/nodes/pipeline.py) | [calculate_contract](../../tests/test_calculate_contract.py) |
| 加载一组宿主扩展 | [宿主声明](../../pynbodyext/_wiring.py)、[加载器](../../pynbodyext/_assembly.py)、[扩展实现](../../pynbodyext/extensions/README.zh-CN.md) | [extension_discovery](../../tests/test_extension_discovery.py)、[host_lifecycle](../../tests/test_host_lifecycle.py) |
| 发布或读取工具目录 | [发布构建脚本](../../scripts/build_disclosure.py)、[安装包读取器](../../pynbodyext/_disclosure.py) | [flat_discovery](../../tests/test_flat_discovery.py)、[disclosure](../../tests/test_disclosure.py) |
| 解析参数和依赖作用域 | [calculate/params/](../../pynbodyext/calculate/params/)、[calculate/nodes/parameter_state.py](../../pynbodyext/calculate/nodes/parameter_state.py)、[calculate/nodes/runtime_base.py](../../pynbodyext/calculate/nodes/runtime_base.py) | [calculate_params](../../tests/test_calculate_params.py)、[pipeline_branch_scopes](../../tests/test_pipeline_branch_scopes.py) |
| 登记类型、编码签名与重建配方 | [calculate/interfaces.py](../../pynbodyext/calculate/interfaces.py)、[calculate/result/signature.py](../../pynbodyext/calculate/result/signature.py)、[calculate/nodes/serde.py](../../pynbodyext/calculate/nodes/serde.py)、[calculate/nodes/recipes.py](../../pynbodyext/calculate/nodes/recipes.py) | [signature_roundtrip](../../tests/test_signature_roundtrip.py)、[readable_keys](../../tests/test_readable_keys.py) |
| 执行、记录和恢复粒子参考系 | [calculate/runtime/engine.py](../../pynbodyext/calculate/runtime/engine.py)、[calculate/runtime/scopes.py](../../pynbodyext/calculate/runtime/scopes.py)、[calculate/runtime/transform_scope.py](../../pynbodyext/calculate/runtime/transform_scope.py)、[calculate/runtime/selection_observations.py](../../pynbodyext/calculate/runtime/selection_observations.py) | [pipeline_scope_versions](../../tests/test_pipeline_scope_versions.py)、[selection_observations](../../tests/test_selection_observations.py) |
| 在实时网格上测量并保存选定字段 | [calculate/bins/query.py](../../pynbodyext/calculate/bins/query.py)、[calculate/bins/executor.py](../../pynbodyext/calculate/bins/executor.py)、[calculate/bins/extensions.py](../../pynbodyext/calculate/bins/extensions.py)、[calculate/bins/archive.py](../../pynbodyext/calculate/bins/archive.py) | [bin_extensions](../../tests/test_bin_extensions.py)、[saved_bins](../../tests/test_saved_bins.py) |
| 对接上游 SPH 渲染器 | [calculate/bins/_sph/_pynbody_render.py](../../pynbodyext/calculate/bins/_sph/_pynbody_render.py)、[calculate/bins/sph_render.py](../../pynbodyext/calculate/bins/sph_render.py) | [pynbody_render_contract](../../tests/test_pynbody_render_contract.py)、[bins_sph_render](../../tests/test_bins_sph_render.py) |
| 将输入关联到版本并编码数值 | [calculate/runtime/logical_identity.py](../../pynbodyext/calculate/runtime/logical_identity.py)、[calculate/runtime/persistence.py](../../pynbodyext/calculate/runtime/persistence.py)、[calculate/store/identity.py](../../pynbodyext/calculate/store/identity.py)、[calculate/store/base.py](../../pynbodyext/calculate/store/base.py)、[calculate/store/codec.py](../../pynbodyext/calculate/store/codec.py) | [sim_identity_store](../../tests/test_sim_identity_store.py)、[result_versions](../../tests/test_result_versions.py) |
| 选择 SQL 方言并更新当前指针 | [sql/base.py](../../pynbodyext/sql/base.py)、[sql/backends.py](../../pynbodyext/sql/backends.py)、[sql/store.py](../../pynbodyext/sql/store.py) | [sql_backends](../../tests/test_sql_backends.py)、[sql_workflows](../../tests/test_sql_workflows.py) |
| 绑定加载器和存储，记录运行和精确版本关联 | [orm/repository.py](../../pynbodyext/orm/repository.py)、[orm/models.py](../../pynbodyext/orm/models.py)、[orm/loading.py](../../pynbodyext/orm/loading.py)、[orm/selections.py](../../pynbodyext/orm/selections.py)、[orm/environment.py](../../pynbodyext/orm/environment.py) | [orm_associations](../../tests/test_orm_associations.py)、[orm_selections](../../tests/test_orm_selections.py) |
| 保存、浏览或恢复精确版本 | [database/database.py](../../pynbodyext/database/database.py)、[database/objects.py](../../pynbodyext/database/objects.py)、[database/_receipts.py](../../pynbodyext/database/_receipts.py) | [database](../../tests/test_database.py)、[database_member_recovery](../../tests/test_database_member_recovery.py) |
| 在同一连接上分页读取元数据 | [database/_query_batch.py](../../pynbodyext/database/_query_batch.py)、[database/result_queries.py](../../pynbodyext/database/result_queries.py) | [database_bind_limits](../../tests/test_database_bind_limits.py)、[study_receipt_reads](../../tests/test_study_receipt_reads.py) |
| 关联目录对象、实测成员与输出 | [database/catalogues.py](../../pynbodyext/database/catalogues.py)、[database/members.py](../../pynbodyext/database/members.py)、[database/member_storage.py](../../pynbodyext/database/member_storage.py)、[database/recipe_queries.py](../../pynbodyext/database/recipe_queries.py)、[database/result_queries.py](../../pynbodyext/database/result_queries.py) | [database_catalogues](../../tests/test_database_catalogues.py)、[database_result_queries](../../tests/test_database_result_queries.py) |
| 追溯主分支并固定研究定义 | [_sublink_io.py](../../pynbodyext/_sublink_io.py)、[sublink.py](../../pynbodyext/sublink.py)、[database/trees.py](../../pynbodyext/database/trees.py)、[database/study.py](../../pynbodyext/database/study.py)、[calculate/study/](../../pynbodyext/calculate/study/) | [branch_study](../../tests/test_branch_study.py)、[study_batches](../../tests/test_study_batches.py) |
| 渲染笔记本卡片与对齐像素 | [calculate/display.py](../../pynbodyext/calculate/display.py)、[calculate/display.css](../../pynbodyext/calculate/display.css)、[imaging/image/data.py](../../pynbodyext/imaging/image/data.py)、[imaging/image/_arrays.py](../../pynbodyext/imaging/image/_arrays.py)、[plot/image/display.py](../../pynbodyext/plot/image/display.py) | [display_styles](../../tests/test_display_styles.py)、[plot_image_bins](../../tests/test_plot_image_bins.py)、[plot_image_logscale](../../tests/test_plot_image_logscale.py) |
| 换算引力输入并调用原生内核 | [gravity/pyn_gravity.py](../../pynbodyext/gravity/pyn_gravity.py)、[gravity/base.py](../../pynbodyext/gravity/base.py)、[cpp/bindings/module.cpp](../../cpp/bindings/module.cpp)、[cpp/measurements/](../../cpp/measurements/) | [pyn_gravity](../../tests/test_pyn_gravity.py)、[gravity_views](../../tests/test_gravity_views.py)、[grid_projection_native](../../tests/test_grid_projection_native.py) |
| 配置日志和可选依赖 | [log.py](../../pynbodyext/log.py)、[util/deps.py](../../pynbodyext/util/deps.py)、[util/_type.py](../../pynbodyext/util/_type.py) | [native_availability](../../tests/test_native_availability.py)、[bins_import_weight](../../tests/test_bins_import_weight.py) |
| 构建并同步两个发行包 | [__init__.py](../../pynbodyext/__init__.py)、[pyproject.toml](../../pyproject.toml)、[setup.py](../../setup.py)、[scripts/sync_distribution_versions.py](../../scripts/sync_distribution_versions.py) | [installation_contract](../../tests/test_installation_contract.py)、[native_build_flags](../../tests/test_native_build_flags.py) |
| 分配工作项编号、生成索引 | [scripts/work_items.py](../../scripts/work_items.py)、[scripts/render_index.py](../../scripts/render_index.py)、[scripts/check_docs.py](../../scripts/check_docs.py) | [docs_work_items](../../tests/test_docs_work_items.py) |

### 修改前核对边界

- 持久键使用完整的计算器签名哈希。[签名内容](../adr/0064-recipe-snapshots.zh-CN.md)只读，调用 `signature.as_dict()` 可得到可编辑的副本。重建要求配方可构造且类型可解析。输入身份、粒子顺序摘要、版本和数值编码各自独立。[外部文件引用](../../pynbodyext/calculate/store/external.py)只记录文件描述。
- [流水线作用域](../adr/0022-pipeline-transform-scopes.md)和[粒子选择记录](../adr/0023-selection-observations.md)规定了跨分支借用数组与异常时恢复参考系的规则。[分箱指南](../../pynbodyext/calculate/bins/README.zh-CN.md)说明哪些测量仍需访问粒子。
- 在调用方事务内回放输入时，用 `AnalysisRepository._get_input_in` 加载身份层级。需要脱离会话使用位置列表时，用 `get_input`。参见[回放与回滚测试](../../tests/test_selection_reads.py)。
- `Catalogues._default` 选择首选目录。登记和回放共享 `_keys_match_membership`，各自保留格式检查。目录宿主、粒子集合与树上的祖先各有独立标识。时间轴保留缺测点及其原因，缺测点没有计算单元。
- 自适应分箱求解器可修改自己的工作数组。检查[权重隔离](../../tests/test_plot_image_adaptive.py)与[通道广播](../../tests/test_plot_image_compose.py)。[图像层边界](../../tests/test_package_layers_contract.py)仅允许在类型注解中引用计算器类型。
- Python 层负责粒子选择和单位。引力、SPH 散射与测量分别有独立内核，见[原生代码指南](../../cpp/README.zh-CN.md)与 [C++ 引力测试](../../cpp/gravity/tests/test_core.cpp)。

### 科学计算源码布局

[宿主扩展](../../pynbodyext/extensions/AGENTS.zh-CN.md)声明操作并共享输入检查。
[数值内核](../../pynbodyext/kernels/README.zh-CN.md)只接收数值，不加载计算器。
[数据产品](../../pynbodyext/products/README.zh-CN.md)负责文件格式，
[分析函数](../../pynbodyext/analysis/README.zh-CN.md)组合历史序列与测量结果。
[属性入口](../../pynbodyext/properties/README.zh-CN.md)按需导出选定名称。

[加载器](../../pynbodyext/_assembly.py)在首次使用时发现六类宿主扩展。独立计算器需显式导入。
[ADR-067](../adr/0067-framework-boundaries.zh-CN.md) 和 [ADR-068](../adr/0068-scientific-inputs.zh-CN.md)
说明当前的导入、输入和配方回放规则。[安装包读取器](../agent/disclosure.zh-CN.md)使用发布时生成的独立英文目录。
运行时注册只影响当前进程的查询，详见 [ADR-069](../adr/0069-flat-disclosure.zh-CN.md)。

## 状态的生命周期

| 生命周期 | 持有者 | 刷新与释放 |
| --- | --- | --- |
| 进程 | 类型和注解注册表、ImageData 操作、日志样式、原生加载探测 | 测试时隔离全局配置。分别处理缺库与二进制损坏。 |
| 上下文 | `DATABASE_CONTEXT`、显示样式、运行时和诊断栈、待保存操作、粒子缓存 | 退出时复原上下文变量。避免并发使用同一可变快照。 |
| 一次执行 | EvalEngine、依赖缓存、坐标变换和 Result 树 | 退出时恢复参考系。恢复失败会阻止其他分支继续运行。 |
| 实时网格 | 查询缓存、父选择路径与派生字段 | 改变测度时清理相关项。修改粒子后重算，SavedBins 仅读取已保存的值。 |
| 一次数据库操作 | 已校验的粒子选择、目录绑定和预取关系 | 各独立事务重新验证，句柄只保留必要标识。 |
| 一次结果检索中的单个回执 | `ResultDiscovery._query` 缓存相同坐标系 JSON 是否满足条件 | 换回执即丢弃布尔值，缓存中不保存展开的粒子列表。 |
| 一次拼图绘制 | `imshow_compose` 为每层解析具名归一化对象，图层与色条共享实例 | 每次绘制重新解析名称。显式传入的实例仍由调用方持有。 |
| 数据库实例 | 引擎、ORM 绑定、当前目录适配器和研究绑定 | 重开后重新绑定。串行作用域 `db.particle_cache()` 保留一个根快照，访问时按字段隔离，退出时释放。 |
| 持久数据 | ORM 关联、结果版本与当前指针、研究定义和导出引用 | 刷新推进当前指针，旧回执仍可追溯。分别校验位置、修订与粒子成员。 |

## 运维与并行开发

- 本库支持笔记本、matplotlib 和可选 SQL 存储。只读模式、数据库 UUID 和输入归属限制数据访问。配方重建与自定义加载器需要可信的项目代码。避免在配方中写入凭据或本机路径。
- SQLAlchemy 仅由 `sql`、`orm`、`database` 直接导入。`postgres` 扩展提供 psycopg 3。pandas 和 PowerBin 按需加载。[Database](../../pynbodyext/database/README.zh-CN.md) 协调 `manual`、`auto` 与 `refresh`。写入确认异常时保留精确回执和原始原因，用于显式恢复。加载失败的结果不进入缓存。
- 通过 Run 查询调用历史，通过结果摘要了解数值元数据，通过[诊断工具](../../pynbodyext/calculate/diagnostics/)查看执行轨迹与耗时，通过日志查看本地输出。
- 工作树按职责分工。用[工作流程](../README.zh-CN.md)预留编号。先改局部声明，集成时从合并后的源码重新生成路由、清单和索引。
- `PYNBODYEXT_OPENMP` 与 `LIBOMP_PREFIX` 控制原生构建。`OMP_NUM_THREADS`、`MPLBACKEND`、`PYTHONUTF8` 配置测试环境。用 `uv.lock` 固定工作区依赖。
- 按模块运行定向用例，再执行 `make check`。数据路径、原生代码或公开行为变更另跑 `make test-all`，原生引力变更还需运行 `make cpp-test`。用[基准测试](../../benchmarks/README.zh-CN.md)跟踪性能趋势，用回归测试保障查询次数和数值等价性。

## 持续集成

[工作流](../../.github/workflows/compatibility.yml)在每次 PR 更新时并行运行 P0、P1，自动取消该 PR 上一次未完成的运行。手动触发默认为 P2，发布前可选择 P3，也可用 `both` 同时运行 P2、P3。SQLite 对比仍需单独启用。

| 层级 | 环境 | 覆盖范围 |
| --- | --- | --- |
| P0 | Ubuntu，Python 3.11–3.14 | 仅安装依赖，验证导入、收集测试，并执行计算器与签名定向测试。依赖原生扩展的模块由 P1、P2 覆盖。 |
| P1 | Ubuntu，Python 3.11 | 检查锁文件、原生构建、发行元数据、Ruff、mypy、文档、目录和快速测试。 |
| P2 | Ubuntu 3.11、Windows 3.14、macOS 3.13 | 验证核心包独立安装，运行全部非数据测试，上传测试结果和 SQLite 测量记录。 |
| P3 | Ubuntu 3.11，每周一 UTC 02:23 或按需触发 | 使用 pandas 和 Gadget、AREPO 快照运行完整测试集，分别验证 PostgreSQL 17 与两个发行包的安装。 |
