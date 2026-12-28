# 术语与架构约束

[English](CONTEXT.md) · [包导航](pynbodyext/README.zh-CN.md) · [测试导航](tests/README.zh-CN.md)

本页说明计算框架与结果存储共用的术语，以及由测试保障的架构约束。
[设计索引](docs/design/README.zh-CN.md)区分当前实现、历史评审和待决提案。
已实现的行为以此处术语、已接受的 ADR 和对应测试为准。早期的 Workspace/Artifact 重建方案仅作历史参考。

只读对应行和本次涉及的约束。通过[源码查询](docs/agent/locate.zh-CN.md)查找消费者与测试。

## 术语与阅读路径

按修改范围选择下表中的详细契约。

| 概念 | 职责与边界 | 详细契约 |
| --- | --- | --- |
| 实时粒子数据 | 快照、视图、数组、单位和字段依赖由 pynbody 管理。按需选用的读取器和局部派生字段沿用同一粒子空间。 | [快照](pynbodyext/snapshots/README.zh-CN.md) · [ADR-080](docs/adr/0080-snapshot-boundary.zh-CN.md) |
| 计算器有向无环图 | EvalEngine 执行节点并产生 Result。CalculatorSignature 通过完整哈希标识配方。 | [节点、变换、观测、分箱与展示](pynbodyext/calculate/REFERENCE.md) |
| Pipeline 与后处理 | Pipeline 共享选择与执行作用域。Postprocessor 从一个源读取公开值，Post 接受已测量的值或绑定计算图。 | [扩展角色](docs/agent/implementation.zh-CN.md) |
| 粒子历史 | 时间轴保留缺帧原因和回执。粒子身份、采样覆盖与物理量有效性分开验证。 | [局部契约](pynbodyext/analysis/AGENTS.zh-CN.md) |
| ResultStore | 带类型的 sim_signature 与计算器哈希共同定位当前版本指针。RecordRef 可固定不可变版本，ValueCodec 负责编解码载荷。 | [身份、持久化与回放](pynbodyext/calculate/store/REFERENCE.md) |
| SQL 后端 | 每个引擎的 SQLBackend 管理连接、读快照、登记、建表和写入。SQLite 路径和 PostgreSQL URL 共用 Database 接口。 | [后端扩展](pynbodyext/sql/AGENTS.zh-CN.md) |
| AnalysisRepository | DataObject 标识输入，Selection 记录成员，Run 记录一次调用，ResultLink 关联固定版本。仓库持有加载器与存储绑定。 | [ORM、加载器、作业和研究记录](pynbodyext/orm/REFERENCE.md) |
| Database | 协调 manual、auto 和 refresh。粒子读写在写事务外进行。载荷与元数据独立提交，恢复需要固定版本回执。 | [输入句柄、目录、成员与恢复](pynbodyext/database/REFERENCE.md) |
| Study | 冻结的定义固定对象与计算顺序。StudyTable 保存可独立使用的观测及固定引用。SubLink 指针独立于目录成员关系定义树拓扑。 | [研究、时间线和粒子复用](pynbodyext/database/REFERENCE.md#database-studies-adr-021) |
| ImageData | 二维图像按 y 行、x 列排列。带类型的分箱网格按 x、y 排列。图像适配层负责转换。 | [几何、操作与展示](pynbodyext/plot/image/REFERENCE.zh-CN.md) |
| Scene 与 Observation | 场景适配测量值或 Calculator。固定的 View 定义具名科学图和可选的线性波段。存储的 Observation 保留相机与传递设置。 | [可视化与文件存储](pynbodyext/viz/README.zh-CN.md) |

[ADR-032](docs/adr/0032-flat-packages-and-sql-backends.md) 记录导入迁移。
计算框架、科学模块和独立结果表均能脱离 SQLAlchemy 使用。根包延迟导出 Database 与 StudyTable。

## 发行包归属（ADR-019）

根发行包 `pynbodyext-core` 独占 `pynbodyext/**` 中的 Python、原生代码和 CSS，也包含可选 ORM 代码。
`packages/pynbodyext` 中的完整发行包 `pynbodyext` 仅提供元数据，依赖完全同版的核心包和 SQLAlchemy >=2.0。
两个包都提供 image、store、postgres、dev、bench、gpu 可选依赖，完整包转发至同版核心包。
导入路径统一为 `pynbodyext.*`。新建的核心包环境可在没有 SQLAlchemy 时进行计算。

唯一手工维护的版本号在 `pynbodyext/__init__.py` 的 `__version__` 中。修改后依次执行
`python scripts/sync_distribution_versions.py` 和 `uv lock`，再一起构建两个发行包。
完整包的源码发行包包含独立可用的元数据。动态可编辑核心包在 uv 锁中可能没有版本字段，
构建后的 METADATA 必须与完整包的精确依赖一致。`make check` 检查同步状态，
[安装契约](tests/test_installation_contract.py)验证元数据和实际源码发行包。
平台验证记录和旧版卸载顺序见[安装矩阵](docs/design/installation-matrix.md)。
运行上下文分别记录两个发行包的版本，未安装的发行包记录为空值。

## 架构约束与回归测试

[架构图](docs/design/architecture.zh-CN.md)展示实现位置与状态生命周期。
运行 `python tests/import_graph.py --cycles` 查看循环，使用 `--eager` 只查看启动导入。
修改约束时应明确记录决策。

| 约束 | 测试 |
| --- | --- |
| calculate 内的模块只依赖同层或下层 | [计算分层](tests/test_layering_contract.py) |
| 每个模块都有明确的层级，导入不越层 | [包分层](tests/test_package_layers_contract.py) |
| 启动导入无环，延迟循环中的有向边逐条登记，按约定加载 SQLAlchemy、pandas 和 PowerBin | [导入图](tests/test_package_layers_contract.py) |
| AnalysisRepository 维护存储与加载器字典，Database 委托绑定 | [包分层](tests/test_package_layers_contract.py)、[粒子缓存](tests/test_particle_cache.py) |
| 带类型身份的回放和回执查询遵循 ADR-006，保留正负浮点零与待写入状态 | [选择回放](tests/test_selection_reads.py)、[研究回执](tests/test_study_receipt_reads.py)、[结果查询](tests/test_database_result_queries.py) |
| SQL 批次遵守当前连接的参数上限，保留调用方事务 | [参数上限](tests/test_database_bind_limits.py) |
| 两种卡片样式共用分发逻辑，分别管理标签和转义 | [卡片样式](tests/test_display_styles.py) |
| 图像按类型确定网格掩码方向，包括方形网格。图层与色条共用具名尺度 | [方向](tests/test_plot_image_bins.py)、[对数尺度](tests/test_plot_image_logscale.py)、[合成](tests/test_plot_image_compose.py) |
| `imaging` 与 `plot` 在运行时不能导入计算器。仅允许 `imaging._display` 在显式显示时导入 `plot._adapters` | [分层](tests/test_package_layers_contract.py)、[注解桥接](tests/test_image_boundary_contract.py) |
| 导入 `viz`、测量标量图和处理像素均不加载 Matplotlib。显示放大不重新采样 | [冷启动](tests/test_imaging_boundaries.py)、[面板](tests/test_viz_panels.py)、[ADR-056](docs/adr/0056-simulation-imaging-and-figures.zh-CN.md) |
| bins 仅在函数内导入绘图，导入计算器时不加载 matplotlib | [导入成本](tests/test_bins_import_weight.py) |
| 仅 bins/_sph/_pynbody_render.py 按固定签名调用 pynbody.sph._render | [渲染契约](tests/test_pynbody_render_contract.py) |
| 每种节点都能编解码和打印，编码器与打印器支持的种类一致 | [签名回放](tests/test_signature_roundtrip.py)、[计算契约](tests/test_calculate_contract.py) |
| 运行选项只声明一次，拼错时按名称报错 | [计算契约](tests/test_calculate_contract.py) |
| 依赖树、节点树、执行树共用遍历与截断提示 | [计算树](tests/test_calculate_render.py) |
| SubLink 可独立导入，持久配方键稳定，两种 SQL 后端都保留回执和读快照 | [导入](tests/test_flat_packages.py)、[后端](tests/test_sql_backends.py)、[流程](tests/test_sql_workflows.py) |
| 两种语言都能从仓库入口到达各层指南，测量名称与源码一致 | [指南和名称](tests/test_package_guides.py) |
