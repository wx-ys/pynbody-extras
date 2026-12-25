# 公开 API 审计

[English](audit.md) · [导航](README.zh-CN.md) · [清单](inventory.csv) · [注册操作](registries.json)

## TASK-0016 的主要发现

去重后的显式导出包含 414 个 Python 类和 260 个函数，共 674 项。其中 39 项缺少自身文档字符串（计算层 24 项、ORM 13 项、SQL 2 项），242 项只有一行，65 项有标准 Examples 段。后续按角色安排优先级。用户直接调用的操作缺少示例，优先级高于配置类缺少公式。

`properties.__all__` 导出 225 个名称。试点使该命名空间内有标准 Examples 段的数量从 10 增至 15。
另外五个试点入口分布在 `calculate`、剖面方法与 `properties.generic` 中。[试点指南](bars.zh-CN.md)对照不同估计方法，说明为何仅凭任务标签无法选对接口。

## TASK-0017 后的覆盖范围

五级行动中已包含[组合示例](workflows.zh-CN.md)和[各分支的入口说明](topics.json)。与上述基线相比，公开接口新增了 `disclose`。properties 索引中 225 个名称均有示例、输出约定和关联操作。全包覆盖情况见下方最新 export 行。成员、候选项和未列出对象单独计数。类的示例不计作方法示例。

## 如何解读

分开统计导出路径与定义。例如 `calculate` 导出的 162 个名称对应 160 条记录。
`Clumps` 与 `ImageClumps` 指向同一对象，`Scope` 与 `TransformScope` 也是如此。
但两个包导出的 `ImageClumps` 接口不同。查找时需核对完整路径和角色。函数与子模块路径相同时，按 `exports` 查公开调用，用 `import_module` 查看模块。

[CSV](inventory.csv) 对每个源码模块、导出对象、额外候选项或成员各记一行。
下表统计当前源码，不含模块、值和类型别名。区域按实现所在包统计，重导出可能计入另一个区域。

- **export** 覆盖所有非私有模块的 `__all__`，包含有条件的原生导出、延迟导出，以及根包的 `__version__`、`logger`、`disclose`、`Database` 和 `StudyTable`。
  包内类与函数按定义模块和限定名合并。值和类型别名按路径分别记录，可能指向同一值。
- **candidate** 覆盖没有 `__all__` 的非私有模块中直接定义且名称公开的函数和类，如 `sublink.SubLinkTree`。
  **unlisted** 是已经声明导出表的模块中其余同类定义。两者都不代表正式支持，推荐前需核对包指南。
- **member** 按声明者记录 Python 方法和属性，共享的私有混入类也纳入统计。包含用户实际操作会用到的
  `__call__`、`__getitem__`、`__iter__`、`__enter__` 和 `__exit__`。赋值别名单独列出，用 `implemented_by` 指向实现。
  例如同一个声明式依赖辅助函数绑定了 107 次，成员文档缺口不能直接当作独立整改数量。
- `parameters` 按实际签名列出参数名，省略接收者，问号表示无法读取签名。`attributes` 列出本类直接声明的公开注解，含配置字段。
  这些列只描述部分运行时信息。`sections` 记录带下划线的标题。`documentation` 和 `summary` 取自源码，排除继承的说明及数据类自动生成的签名。
- `role` 根据计算器继承关系、协议和部分结果、配置命名约定分类。普通记录既可能是输入也可能是输出。
  清单不枚举未导出的私有辅助函数、外部基类、无注解的实例数据、没有 Python 定义的动态合成属性和底层 C++ 符号。

<!-- api-audit -->

562 个模块 · 1563 条导出路径 · 742 条导出记录 · 338 个候选定义 · 60 个未列出定义 · 1767 个成员

| 范围 | 合计 | 显式导出 | 无文档 | 单行 | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `candidate` | 338 | 0 | 83 | 206 | 2 | 1 | 3 | 2 | 3 |
| `export` | 686 | 686 | 0 | 0 | 448 | 445 | 156 | 637 | 686 |
| `member` | 1767 | 0 | 0 | 1422 | 117 | 115 | 0 | 94 | 153 |
| `unlisted` | 60 | 0 | 19 | 33 | 2 | 2 | 0 | 0 | 0 |
| **Σ** | 2851 | 686 | 102 | 1661 | 569 | 563 | 159 | 733 | 842 |

| 源码所属区域 | 合计 | 显式导出 | 无文档 | 单行 | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `_disclosure` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `calculate` | 1373 | 244 | 54 | 881 | 173 | 163 | 66 | 248 | 320 |
| `database` | 207 | 4 | 31 | 161 | 1 | 1 | 3 | 4 | 4 |
| `extensions` | 470 | 161 | 9 | 270 | 154 | 164 | 2 | 173 | 173 |
| `filters` | 39 | 10 | 0 | 29 | 10 | 10 | 0 | 10 | 10 |
| `gravity` | 11 | 4 | 0 | 0 | 8 | 6 | 0 | 8 | 8 |
| `imaging` | 204 | 52 | 1 | 82 | 64 | 66 | 17 | 64 | 95 |
| `log` | 11 | 3 | 3 | 5 | 3 | 3 | 0 | 3 | 3 |
| `orm` | 80 | 23 | 1 | 40 | 4 | 4 | 18 | 22 | 23 |
| `plot` | 89 | 32 | 0 | 44 | 30 | 31 | 7 | 32 | 36 |
| `properties` | 79 | 74 | 0 | 0 | 49 | 46 | 27 | 79 | 79 |
| `sql` | 49 | 9 | 3 | 36 | 5 | 5 | 2 | 9 | 9 |
| `sublink` | 11 | 0 | 0 | 3 | 7 | 5 | 1 | 8 | 8 |
| `transforms` | 11 | 4 | 0 | 6 | 4 | 4 | 0 | 4 | 4 |
| `util` | 53 | 9 | 0 | 25 | 10 | 12 | 3 | 9 | 10 |
| `viz` | 163 | 56 | 0 | 79 | 46 | 42 | 13 | 59 | 59 |
| **Σ** | 2851 | 686 | 102 | 1661 | 569 | 563 | 159 | 733 | 842 |

| 角色 | 合计 | 显式导出 | 无文档 | 单行 | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `calculator` | 3 | 3 | 0 | 0 | 2 | 2 | 0 | 3 | 3 |
| `class` | 158 | 74 | 26 | 44 | 43 | 32 | 18 | 65 | 75 |
| `configuration` | 8 | 6 | 0 | 0 | 5 | 2 | 2 | 6 | 6 |
| `enum` | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 7 |
| `exception` | 12 | 12 | 0 | 0 | 0 | 0 | 7 | 12 | 12 |
| `filter` | 14 | 13 | 0 | 1 | 13 | 13 | 0 | 13 | 13 |
| `function` | 512 | 268 | 61 | 145 | 248 | 250 | 0 | 245 | 269 |
| `interface` | 26 | 23 | 1 | 2 | 4 | 9 | 2 | 16 | 23 |
| `measurement` | 75 | 74 | 0 | 1 | 69 | 74 | 0 | 74 | 74 |
| `method` | 1439 | 0 | 0 | 1131 | 117 | 105 | 0 | 77 | 130 |
| `pipeline` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `post` | 29 | 22 | 3 | 4 | 22 | 22 | 0 | 22 | 22 |
| `postprocessor` | 33 | 33 | 0 | 0 | 32 | 32 | 1 | 32 | 33 |
| `property` | 328 | 0 | 0 | 291 | 0 | 10 | 0 | 17 | 23 |
| `record` | 183 | 127 | 11 | 42 | 7 | 6 | 114 | 121 | 128 |
| `result` | 17 | 17 | 0 | 0 | 0 | 0 | 15 | 16 | 17 |
| `transform` | 6 | 6 | 0 | 0 | 6 | 5 | 0 | 6 | 6 |
| **Σ** | 2851 | 686 | 102 | 1661 | 569 | 563 | 159 | 733 | 842 |

### 同名但定义不同的导出

- `pynbodyext.extensions.image_posts.morphology.ImageClumps` · `pynbodyext.extensions.postprocessors.clumps.ImageClumps`
- `pynbodyext.plot.panels.layers.Panel` · `pynbodyext.viz.layers.Panel`
- `pynbodyext.plot.panels.layout.PanelGrid` · `pynbodyext.viz._panels.PanelGrid`
- `pynbodyext.database.study.StudyPersistenceError` · `pynbodyext.orm.study.StudyPersistenceError`
- `pynbodyext.plot.panels.partition.partition` · `pynbodyext.viz._panels.partition`

### 与子模块同路径的函数

- `pynbodyext.properties.surface_transport` → `pynbodyext.extensions.postprocessors.surface_transport.surface_transport`
- `pynbodyext.properties.velocity_spectrum` → `pynbodyext.extensions.postprocessors.velocity_spectrum.velocity_spectrum`
- `pynbodyext.imaging.volume.render` → `pynbodyext.imaging.volume.render.render`
- `pynbodyext.plot.panels.partition` → `pynbodyext.plot.panels.partition.partition`

<!-- /api-audit -->

## 动态操作与后续优先项

[注册信息](registries.json)覆盖隔离加载 calculate 和 properties 后的内置默认项，分开记录 93 个可提示字段、71 个隐藏定义、
17 个科学查询工厂、11 个统计匹配器、5 个变换和 31 个 Post ID。三个图像视图分别提供处理、显示和 Post 操作。
查询语法还能产生更多组合。
可见性、轴相容性、当前数据可用性与可回放性需要分别检查。区分 `image.smooth` 与 `volume.smooth`。
不包括测试插件和任意用户注册项。

1. **优先处理会改变科学含义的选择**。在[恒星棒试点](bars.zh-CN.md)之后，处理 Toomre Q 的引力选区、带符号标量流率与分相输运的区别。核对空输入、掩码和单位。
2. **检查返回对象上的操作**。`Fit`、`ProfilePlan` 和 `CurveJob` 已有经过测试的示例。成员层优先说明输入、归档值限制或失败状态与类级约定不同的方法。
3. **显式说明副作用**。开放自主操作前，区分 `Database` 的读写路径，说明存储快照和恢复语义。候选操作中排除结果记录和配置类型。

## 复现

使用项目固定的 Python 3.11 完整开发环境，包含已编译原生扩展和 SQLAlchemy。仅审计进程导入全部公开模块。
在仓库根目录运行以下命令，去掉 `--check` 可重新生成。一起复核 CSV 及两份报告中的生成表格。
清单记录声明，尚未对每个操作逐项验证数值。

```sh
uv run --no-sync python scripts/audit_api.py --check
uv run --no-sync python scripts/audit_registries.py --check
uv run --no-sync python scripts/build_disclosure.py --check
uv run --no-sync python -m pytest -q tests/test_api_audit.py tests/test_registry_audit.py
```
