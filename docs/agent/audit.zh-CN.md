# 公开 API 审计

[English](audit.md) · [导航](README.zh-CN.md) · [清单](inventory.csv) · [注册操作](registries.json)

## 如何解读当前清单

[当前目录](disclosure.zh-CN.md)从公开接口和已登记的宿主操作生成扁平列表，按类型和计算系统筛选。
[组合示例](workflows.zh-CN.md)展示多个工具怎样配合。示例覆盖率与计算是否适用于某个快照应分别判断。

区分定义、导出路径和选取工具时使用的 ID。同一个对象可以有若干导入别名。
例如两个包各自定义了 `ImageClumps`，需要核对完整路径和角色。函数与子模块路径相同时，
按 `exports` 查公开调用，用 `import_module` 查看模块。

[CSV](inventory.csv) 对每个源码模块、导出对象、额外候选项或成员各记一行。
下表统计当前源码，不含模块、值和类型别名。区域按实现所在包统计，重导出可能计入另一个区域。

- **export** 覆盖所有非私有模块的 `__all__`，包含有条件的原生导出、延迟导出，以及根包的 `__version__`、`logger`、`disclose`、`Database` 和 `StudyTable`。
  还包含受信扩展目录中符合协议的、由本模块定义的公开计算器、筛选器和变换器。它们可通过定义路径入选，无需重复声明顶层别名。
  包内类与函数按定义模块和限定名合并。值和类型别名按路径分别记录，可能指向同一值。
- **candidate** 覆盖没有 `__all__` 的非私有模块中直接定义且名称公开的函数和类，如 `sublink.SubLinkTree`。
  **unlisted** 是已经声明导出表的模块中其余同类定义。两者都不代表正式支持，推荐前需核对包指南。
- **member** 按声明者记录 Python 方法和属性，共享的私有混入类也纳入统计。包含用户实际操作会用到的
  `__call__`、`__getitem__`、`__iter__`、`__enter__` 和 `__exit__`。赋值别名单独列出，用 `implemented_by` 指向实现。
  统计成员文档的整改数量时，先检查多个绑定是否共享同一实现。
- `parameters` 按实际签名列出参数名，省略接收者，问号表示无法读取签名。`attributes` 列出本类直接声明的公开注解，含配置字段。
  这些列只描述部分运行时信息。`sections` 记录带下划线的标题。`documentation` 和 `summary` 取自源码，排除继承的说明及数据类自动生成的签名。
- `role` 根据计算器继承关系、协议和部分结果、配置命名约定分类。普通记录既可能是输入也可能是输出。
  清单不枚举未导出的私有辅助函数、外部基类、无注解的实例数据、没有 Python 定义的动态合成属性和底层 C++ 符号。

<!-- api-audit -->

658 个模块 · 1547 条导出路径 · 916 条导出记录 · 607 个候选定义 · 67 个未列出定义 · 2036 个成员

| 范围 | 合计 | 显式导出 | 无文档 | 单行 | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `candidate` | 607 | 0 | 89 | 426 | 26 | 28 | 4 | 36 | 39 |
| `export` | 860 | 860 | 0 | 0 | 574 | 565 | 189 | 805 | 860 |
| `member` | 2036 | 0 | 0 | 1623 | 164 | 164 | 0 | 129 | 184 |
| `unlisted` | 67 | 0 | 5 | 51 | 2 | 2 | 0 | 0 | 0 |
| **Σ** | 3570 | 860 | 94 | 2100 | 766 | 759 | 193 | 970 | 1083 |

| 源码所属区域 | 合计 | 显式导出 | 无文档 | 单行 | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `_disclosure` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `analysis` | 286 | 129 | 0 | 104 | 101 | 101 | 52 | 141 | 137 |
| `calculate` | 1374 | 236 | 35 | 886 | 191 | 186 | 66 | 279 | 349 |
| `database` | 210 | 4 | 31 | 162 | 1 | 1 | 3 | 4 | 4 |
| `extensions` | 574 | 186 | 9 | 347 | 200 | 210 | 2 | 216 | 217 |
| `filters` | 43 | 11 | 0 | 32 | 11 | 11 | 0 | 11 | 11 |
| `gravity` | 21 | 10 | 0 | 0 | 12 | 8 | 0 | 11 | 14 |
| `imaging` | 296 | 76 | 1 | 143 | 77 | 75 | 23 | 90 | 121 |
| `kernels` | 213 | 39 | 11 | 140 | 32 | 32 | 2 | 38 | 44 |
| `log` | 11 | 3 | 3 | 5 | 3 | 3 | 0 | 3 | 3 |
| `orm` | 82 | 23 | 1 | 42 | 4 | 4 | 18 | 22 | 23 |
| `plot` | 90 | 32 | 0 | 44 | 31 | 32 | 7 | 33 | 37 |
| `products` | 19 | 16 | 0 | 3 | 15 | 12 | 1 | 16 | 16 |
| `snapshots` | 25 | 3 | 0 | 21 | 2 | 2 | 0 | 3 | 3 |
| `sql` | 57 | 9 | 3 | 43 | 5 | 5 | 2 | 9 | 9 |
| `sublink` | 11 | 0 | 0 | 3 | 7 | 5 | 1 | 8 | 8 |
| `transforms` | 13 | 4 | 0 | 8 | 4 | 4 | 0 | 4 | 4 |
| `util` | 71 | 13 | 0 | 37 | 14 | 16 | 3 | 13 | 14 |
| `viz` | 173 | 65 | 0 | 80 | 55 | 51 | 13 | 68 | 68 |
| **Σ** | 3570 | 860 | 94 | 2100 | 766 | 759 | 193 | 970 | 1083 |

| 角色 | 合计 | 显式导出 | 无文档 | 单行 | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `calculator` | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 3 | 3 |
| `class` | 170 | 78 | 26 | 46 | 46 | 33 | 18 | 72 | 84 |
| `configuration` | 8 | 6 | 0 | 0 | 5 | 2 | 2 | 6 | 6 |
| `enum` | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 7 |
| `exception` | 13 | 13 | 0 | 0 | 0 | 0 | 7 | 13 | 13 |
| `filter` | 15 | 14 | 0 | 1 | 14 | 14 | 0 | 14 | 14 |
| `function` | 849 | 349 | 55 | 377 | 342 | 345 | 0 | 341 | 371 |
| `interface` | 26 | 23 | 1 | 2 | 4 | 9 | 2 | 16 | 23 |
| `measurement` | 87 | 86 | 0 | 1 | 81 | 86 | 0 | 86 | 86 |
| `method` | 1663 | 0 | 0 | 1288 | 164 | 154 | 0 | 110 | 159 |
| `pipeline` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `post` | 35 | 27 | 0 | 0 | 33 | 35 | 0 | 35 | 35 |
| `postprocessor` | 55 | 55 | 0 | 0 | 55 | 55 | 1 | 55 | 55 |
| `property` | 373 | 0 | 0 | 335 | 0 | 10 | 0 | 19 | 25 |
| `record` | 214 | 148 | 12 | 50 | 12 | 6 | 124 | 143 | 150 |
| `result` | 45 | 44 | 0 | 0 | 0 | 0 | 39 | 43 | 45 |
| `transform` | 6 | 6 | 0 | 0 | 6 | 6 | 0 | 6 | 6 |
| **Σ** | 3570 | 860 | 94 | 2100 | 766 | 759 | 193 | 970 | 1083 |

### 同名但定义不同的导出

- `pynbodyext.extensions.image_posts.morphology.ImageClumps` · `pynbodyext.extensions.postprocessors.clumps.ImageClumps`
- `pynbodyext.extensions.image_posts.morphology.Isophote` · `pynbodyext.imaging.image.isophote_profile.Isophote`
- `pynbodyext.plot.panels.layers.Panel` · `pynbodyext.viz.layers.Panel`
- `pynbodyext.plot.panels.layout.PanelGrid` · `pynbodyext.viz._panels.PanelGrid`
- `pynbodyext.database.study.StudyPersistenceError` · `pynbodyext.orm.study.StudyPersistenceError`
- `pynbodyext.plot.panels.partition.partition` · `pynbodyext.viz._panels.partition`
- `pynbodyext.imaging.photometry._render.render` · `pynbodyext.imaging.volume.render.render`

### 与子模块同路径的函数

- `pynbodyext.imaging.volume.render` → `pynbodyext.imaging.volume.render.render`
- `pynbodyext.plot.panels.partition` → `pynbodyext.plot.panels.partition.partition`

<!-- /api-audit -->

## TASK-0016 的历史基线

首次审计统计了 414 个导出类和 260 个函数。共计 674 个定义中，39 项缺少自身文档字符串
（计算层 24 项、ORM 13 项、SQL 2 项），242 项只有一行，65 项有标准 Examples 段。
[恒星棒试点](bars.zh-CN.md)将 `properties.__all__` 中 225 个名称的 Examples 覆盖数从 10 增至 15。
后续的 TASK-0017 补齐了全包导出类和函数的文档字符串与示例。[现行目录](disclosure.zh-CN.md)
采用 [ADR-069](../adr/0069-flat-disclosure.zh-CN.md) 定义的扁平列表。

## 注册操作与核对要点

在[注册信息](registries.json)中查看当前构建的 `counts`。`listed` 和 `hidden` 分别统计默认可列出的派生列与通过工厂使用的派生列。
`query_factories` 列出查询构造器，`statistics` 列出统计匹配器的代表性名称，`transforms` 是分箱字段变换。
另有分箱轴、查询语法、Post 操作和图像视图。目录不枚举所有可能的参数值，也不跟踪安装后的进程内注册。

1. 对比[恒星棒示例](bars.zh-CN.md)中的估计量，检查所需字段、条件依赖、参考系、空输入、掩码和单位。
2. 区分 `image.smooth` 和 `volume.smooth` 等同名操作的接收者。几何匹配后再验证实时数据是否可用、存档能否回放。
3. 检查方法自身的输入、失败状态和副作用。区分数据库读写路径以及快照和恢复语义。

## 复现

在含原生扩展和 SQLAlchemy 的完整 Python 3.11 开发环境中，从仓库根目录运行。
第一条命令按当前源码输出 JSON 诊断，第二条核对生成物，最后一条验证来源和示例。
需要更新时运行 `uv run --no-sync python scripts/refresh_disclosure.py`，一起复核 CSV、注册信息和两份报告的生成区域。

```sh
uv run --no-sync python scripts/build_disclosure.py --audit-docs
uv run --no-sync python scripts/refresh_disclosure.py --check
uv run --no-sync python -m pytest -q tests/test_api_audit.py tests/test_registry_audit.py tests/test_bin_operation_sources.py
```
