# ADR-029 · Implementation ownership and dependency checks / 实现归属与依赖检查

2026-12-12 · Implementation merged / 实现已合并 · [PR #62](https://github.com/wx-ys/pynbody-extras/pull/62) · TASK-0004

This record covers local implementation choices within the existing layers. It grants no approval for changes to the calculator architecture, native code, import order, scientific semantics or durable formats. [Ownership map](../design/architecture.md) · [Evidence](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0004/handoff.md)

## Choices and deletion test / 取舍与删除检验

| Operation | Alternatives considered | Chosen owner and cost of removing it |
| --- | --- | --- |
| Browse an Input | Hold detached ORM state, query every handle, or pass the already-read key | Input keeps its immutable key. A single name rule covers direct access and collection lookup. Removing this reuse restores per-item IO. Live properties still read fresh rows. |
| Replay a Selection | Cache a decoded object across calls or return the checked pair from one read | `AnalysisRepository._read_selection` keeps the definition with its source row. A long-lived cache could hide tampering. Each Run transaction still validates independently. |
| Read a bound halo result | Re-read membership or use the verified object binding in the same lookup | `Results._lookup` owns alias and signature resolution. Removing it would split lookup policy or re-read a large index block. A distinct unbound input needs independent validation. |
| Load input relations | Repeat eager options, globally join every relationship, or select per purpose | `_input_relations` owns the hierarchy. Locations remain opt-in collections. A global eager policy would penalize metadata browsing. |
| Bind stores and loaders | Write through repository dictionaries, share a mutable mapping, or delegate validated writes | The repository owns both dictionaries. Database installs the tracked store once sessions exist. Constructor and rebinding APIs retain their own validation errors. No public store replacement API. |
| Align pixels | Rewrap each operand, special-case individual callers, or normalize at `aligned_values` | The common conversion knows array orientation. Exact plain float images skip rewrapping. Array subclasses preserve their metadata path. Two forwarding helpers were removed. |
| Prepare gravity inputs | Duplicate setup or combine both solvers into one generic dispatch | `_prepare_gravity` owns shared unit conversion and constructor options. The two physical quantities retain separate method selection and units. |
| Configure logging | Copy format and color constants at each reset or share the existing formatter policy | `_formats` and `_default_palette` supply the defaults. Stream updates reuse `set_format`. Historical names and in-place palette updates remain observable. |
| Check architecture | Maintain hand-drawn edges, add an analyzer dependency, or reuse the existing test scanner | The same AST walk powers the package, calculator, image and startup checks and the printable graph. The cycle inventory is reviewed debt. Clearing a cycle also removes its inventory entry. |
| Maintain work items | Four parsers, a new command framework, or one small shared module | `scripts/work_items.py` defines identities, file enumeration and table escaping. Existing CLI entry points keep distinct failure policies. |

## Follow-up decisions / 第二轮取舍

| Operation | Decision and trade-off |
| --- | --- |
| Validate a number catalogue | `_capture_catalogue` converts the integer vector once and returns its original key order alongside the serialized bytes. Capture and replay share `_keys_match_membership`. Equal cardinality and complete coverage check duplicates without sorting or keeping a second set. Each caller still owns its schema, error and revision checks. |
| Read registered metadata | `Catalogues._default` checks the preferred ID against one validated inventory. Input and halo representations format one live row. An existence check projects the binding key, while a separate membership read still validates the payload. No state is retained between calls. |
| Validate replay within a transaction | `AnalysisRepository._get_input_in` requests the hierarchy on a cache miss in the caller's Session. It leaves pending changes, rollback and the identity map under the caller's control. Detached reads continue to load locations. |
| Prepare a partition | `_cell_coordinates` enumerates valid cells in the order used by boolean indexing. Pass the solver its own copy of the selected capacities. `_aggregate` returns both values and counts, and only selected pixels are painted. This keeps weighted results independent of solver mutations. |
| Combine maps | `create_map_mask` broadcasts the coordinate axes and supplies both complementary weights. `_broadcast_weight` checks the leading shape for pairs and stacks. Alpha compositing retains its original order of operations. |

目录登记与重放核对同一组编号，保留原顺序和修订哈希。已登记的对象每次重新取数，各次写事务保持独立。分箱只为有效像素创建坐标，求解器使用独立的容量副本。图像拼接共用权重广播规则，透明度仍按原顺序计算。

## Preserved distinctions / 必须保留的差异

- The core package can calculate without SQLAlchemy. The full distribution only contributes metadata. Lazy public aliases are part of the API. The compiled extension and the fallback paths have different availability contracts.
- 签名、粒子身份、版本回执、可移植 Study 和数值载荷各有编码约束。不可把所有 JSON 调用替换成一种序列化器。SampleTable、ORM StudyReport 和 StudyTable 对缺失、错误和版本引用的定义不同。
- 当前结果指针、不可变历史版本和元数据确认分开管理。预检、开始执行和完成时的校验分别覆盖并发窗口。仅合并同一次读取中的重复工作。
- 同一快照上的成员重叠、目录宿主关系和跨快照 SubLink 指针分别有自己的权威来源。历史 family layout 与当前快照都需要验证。
- Notebook 卡片的富文本和受限 HTML 需要不同渲染器。`bins/plot.py` 负责延迟加载，移除会把绘图依赖带入计算器启动路径。

## Review boundary / 评审边界

The existing ADRs and [CONTEXT](../../CONTEXT.md) govern production behavior. The [original audit](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0004/en.md) identified changes for separate decisions. Follow the [current work index](../work/INDEX.md) for outstanding items. No stored values, calculator keys, table layouts or native algorithms were migrated.
