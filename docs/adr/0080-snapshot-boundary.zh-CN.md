# ADR-080 · 原生快照与限定作用域的粒子派生字段

[English](0080-snapshot-boundary.md) · [实现](../../pynbodyext/snapshots/README.zh-CN.md) · [AREPO](../arepo.zh-CN.md) · [粒子族视图](0030-filter-family-views.md)

提请人工审查。依据工作区锁定的 pynbody 2.8.0 与 h5py 3.16.0 实现。

## 决策

实时粒子集合以 pynbody 的 SimSnap 表示。选择结果沿用 SubSnap、FamilySubSnap、数组存储、单位上下文和依赖图。文件语义有特殊要求时扩展读取器。只有当输入字段已足够确定结果，无需选择模型、参考系、尺度、样本或时代时，才注册逐粒子派生字段。科学定义、配方、工作流执行、来源记录及脱离快照的产物由本项目负责。

依赖方向为产品层 → 快照层 → 数值内核与工具。快照层不导入计算器、数据库或分析实现。已有格式保持普通 `pynbody.load` 路径。仅 `load_arepo` 通过显式文件管理器和优先级选用校验子类。普通读取器发现也会遍历子类，因此其他探测都由这个子类明确放行给原有读取器。

## 分项审查

| 范围 | 决定与依据 |
| --- | --- |
| [原始快照](../../pynbodyext/snapshots/_loader.py) | 扩展 ArepoHDFSnap。复用名称与粒子族映射、LoadControl、HDFArrayLoader、文件头常量质量、软化长度、变换和持续单位转换。分配前校验别名、分片间的列定义以及跨类型合并条件。拒绝不完整或冲突的物质列。保留原生 take 顺序并检查整数边界。 |
| [分片访问](../../pynbodyext/snapshots/arepo.py) | 扩展 Gadget HDF 管理器，接受目录、前缀和指定分片。当指定单个分片时原生读取器会只读取该片。扩展校验按编号排列的完整文件集，包含计数高位和零行分组。沿用原生批量读取与 h5py 回退路径。 |
| [流式读取](../../pynbodyext/products/arepo.py) | 保留脱离快照的列说明、区域和形成时刻筛选、原始粒子类型、精确 ID 及指定行数的物理量分块。原生粒子族可能合并两种暗物质分辨率、跳过示踪粒子并加载整列。输出首块前校验全部请求列与筛选列，匹配块内每列只经同一管理器读取一次。 |
| [单位](../../pynbodyext/snapshots/_arepo_schema.py) | 用 pynbody Unit 表达式和转换上下文处理 a、h。保留既有测量采用的 AREPO 太阳质量与 kpc 舍入常数。按 CGS 属性直接换算标准质量单位，所得 Msol 数值约高 0.029%。存在原生单位属性时校验。其他自带完整单位说明的列由原生读取器解释。 |
| [显式列映射](../../pynbodyext/products/particle_chunks.py) | 对不具备快照结构的 HDF5 文件，保留用户指定数据集和分量的适配器，共享物理比例和 SimArray 输出。内存分块使用普通快照切片。归约分块不能限制原生读取器的整列加载。 |
| [粒子族访问](../../pynbodyext/util/_particle_fields.py) | 读取器和[筛选结果](../../pynbodyext/calculate/runtime/input.py)共用一个带保护的 FamilySubSnap。检查全局同名字段遮蔽，包括按需副本的源快照。保留两个条件的求值作用域、父选区顺序和重复索引。整数匹配需要查询位置、缺失行和有符号与无符号整数混用时的精度。原生稀疏晕映射器可能先对查询排序。 |
| [气体字段](../../pynbodyext/snapshots/derived.py) | 采用限定类作用域的[原生派生机制](https://pynbody.readthedocs.io/latest/tutorials/derived.html)、只读结果和原生失效机制。存储字段和原生配方优先。与[科学模型](../thermochemistry.zh-CN.md)共享[成分、密度、质量及温度计算](../../pynbodyext/kernels/thermochemistry.py)。禁止全局注册到 SimSnap。 |
| [计算与缓存](../../pynbodyext/database/particle_cache.py) | 保留用户绑定、身份、选区记录、配方和结果版本固定机制。采用原生按需副本隔离。副本重新推导源快照已经缓存的派生量，保持自身的失效依赖。自定义读取器或部分加载持久化时需独立的逻辑读取器。 |
| [测量数组](../../pynbodyext/calculate/bins/arrays.py) | BinsArray 在 SimArray 上附加网格形状、几何与查询元数据。测量字段缓存、SavedBins、时间线、研究表、图像和结果记录的生命周期与粒子不同，保留各自的有效性、序列化与恢复规则。 |
| [业务格式](../../pynbodyext/products/README.zh-CN.md) | 保留网格、字段、PPV、FITS、表格和流式可视化编解码、[SubLink 拓扑](../../pynbodyext/_sublink_io.py)、目录关联与 X 射线表。这些格式表示分析产物、外部标定或成员关系，无需另建原始快照容器。 |
| [诊断](../../pynbodyext/calculate/diagnostics/observer.py) | 保留按需启用、可恢复的读取与推导观测。选区溯源只查看已有数组元数据，避免触发额外读取。两者均不提供数组值。 |
| 数值设施与科学算法 | 对适配的粒子查询复用 pynbody KDTree 和 SPH 设施。目录、网格、周期边界等场景按各自查询契约保留 cKDTree 与专用原生内核。已有晕、定向、时间及恒星族接口维持原状。新增物理定义使用项目内核。 |
| 示例和独立核验 | [恒星光度](../../examples/render_stellar_dust.py)使用原生映射后的粒子列，孤立模拟的时钟只读文件头元数据。[网格基准](../../benchmarks/compare/viz_snapshot_mesh.py)在校验结构后使用原生 CGS 转换，保留原基准约定。独立标定验证可直接读取参考属性与表格。 |

## 升级与失效校验

pynbody 2.8 每次调用 `physical_units()` 都重新创建基准单位。原生换算缓存的键包含这些对象，单位哈希取决于对象身份，连续处理多个快照会重复投影相同量纲并保留重复记录。GasFieldSnap 仅在默认基准下校验单位与标签一致后，向原生缓存传入同一组单位对象。自定义基准保留自己的标签和尺度。不同快照只共享目标单位，实际换算仍使用各自的 a 和 h。若上游更改单位哈希或缓存策略，应重新检查此处适配。

[h5py 3.15 的对象注册表泄漏](https://github.com/h5py/h5py/issues/2771)也影响元数据读取。循环读取十个真实输出时，每轮回收后根快照、副本和 HDF5 打开文件数均为零，但 3.15.1 下 Python 分配块数持续增长。原生 pynbody 和直接读取 h5py 属性都能复现。保持 h5py 最低版本，排除 3.15.0 与 3.15.1。应用 [3.16 修复](https://github.com/h5py/h5py/pull/2783)后，同一实验中 Python 分配块增量减少了 99% 以上。变更锁文件时分别检查进程内存和残留对象。

[上游 Gadget HDF 读取器](https://pynbody.readthedocs.io/latest/reference/_autosummary/pynbody.snapshot.gadgethdf.html)的部分扩展点为私有方法。2.8 版的文件管理器、粒子族映射、数组钩子和待合并队列需要专门测试。若分配后读盘失败，必须在 SimSnap 尝试按缺列处理之前撤销新目标和对应的合并任务，并保留其他粒子族已读数据。扩展只读。

keys 反映已经物化的数组。已提供的 ID、标记与矢量统一通过 [stored_field](../../pynbodyext/util/README.zh-CN.md) 读取。仅关闭延迟派生仍可能把已缓存的模型值当作实测输入。手工解除派生关系的列视为已提供。原生副本适配层从可加载键中剔除已缓存配方，保留继承的定义以及自定义读取器的副本入口。

按需复制通过原生粒子族视图赋值。2.8 版在赋值与合并时均优先使用第一个粒子族的类型，先读 uint32 可能截断后续的 uint64 ID。在加载期间保留输入类型，合并时将公共类型传给原生机制。选区可能恰好只包含两个具有同名但含义不同的列的粒子族。当形状或单位无法安全统一时，保留各自的列。读取整个文件时仍要求列结构一致。

粒子族写入从根快照触发失效。2.8 版中，切片后的 SimArray 沿底层数组逐层查找时可能重复选取同一个粒子族。再次选取该族时保留原视图，使通过 `s.gas[:2]` 和 `s[:2].gas` 的写入都能通知根快照。删除输入列或中间量、新增此前缺失的备选列也应使相关结果失效。通过所属粒子族清除气体专属结果，根快照或混合选区的失败读取应保留原气体缓存。直接写 NumPy 视图或手工修改尺度因子、单位标签超出原生依赖协议。切换时代时重新打开快照。

升级时运行[按需加载](../../tests/test_arepo_snapshot.py)、[分块读取](../../tests/test_arepo.py)、[气体字段](../../tests/test_snapshot_fields.py)、[Gadget 缓存](../../tests/test_particle_cache_gadget.py)与[分层检查](../../tests/test_package_layers_contract.py)。联合物理守恒、平滑选择、参考系与跨快照计算保留在计算器或历史分析层。
