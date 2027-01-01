# 追踪输入、配方和运行记录

[English](README.md) · [包导航](../README.zh-CN.md) · [行为契约](REFERENCE.md) · [维护指引](AGENTS.zh-CN.md)

日常保存与检索从 [Database](../database/README.zh-CN.md) 开始。
需要自行管理元数据、绑定项目加载器或选择不同的命名[结果存储](../calculate/store/README.zh-CN.md)时，使用 `AnalysisRepository`。

| 问题 | 对象与实现 |
| --- | --- |
| 哪个模拟、哪次输出、哪组粒子？ | [Simulation、Timestep、DataObject、Selection](models.py) |
| 如何重建同一输入？ | [DataLocation 与加载器](loading.py)、[选择回放](selections.py) |
| 执行了什么、产生或复用了哪个版本？ | [Recipe、Run、ResultLink](models.py)、[AnalysisRepository](repository.py) |
| 如何重放根输入任务或依次执行一组测量？ | [JobSpec](jobs.py)、[run_study 与 StudyReport](study.py) |

## 记录一次测量

假设当前目录中有名为 `snapshot_099` 的快照，先登记其逻辑标识和本地路径。
示例将元数据和测量值分别保存在两个 SQLite 文件中。

```python
from pathlib import Path

import pynbody
from pynbodyext.calculate import LogicalSnapshotIdentity
from pynbodyext.orm import AnalysisRepository
from pynbodyext.properties import ParamSum
from pynbodyext.sql import SQLAlchemyResultStore

payloads = SQLAlchemyResultStore("sqlite:///payloads.sqlite")
repo = AnalysisRepository(
    "sqlite:///metadata.sqlite",
    stores={"results": payloads},
    loaders={"default": pynbody.load},
)
try:
    data = repo.register_input(
        LogicalSnapshotIdentity("project", "simulation", "099"),
        location=str(Path("snapshot_099").resolve()),
    )
    recorded = repo.run_input(ParamSum("mass"), data.id, store_name="results")
    assert repo.fetch_result(recorded.run.id).store_ref == recorded.result.store_ref
finally:
    repo.engine.dispose()
    payloads.engine.dispose()
```

每次执行都会新建一条 `Run` 记录。若第二次计算命中缓存，两条成功记录可通过各自的
`ResultLink` 指向同一结果版本。重新打开时需恢复相同的加载器和存储绑定。
粒子数据发生变化时，应更新输入修订号。

对于已加载的快照，`repo.run(calc, sim, sim_identity=provider, store_name="results")`
只解析一次输入身份，登记、计算和固定的结果版本共用同一修订号。用 `take=` 等方式
部分加载时，须提供逻辑身份及专用加载器，按原顺序重现同一组粒子。
没有独立身份的部分加载会在登记前被拒绝。

`repo.fetch_result(run_id)` 检查关联后只读取一次已关联的固定版本。`audit()`
和 `finish_run()` 仍会独立检查该版本是否存在，无需解码科学数值。

手动管理执行时，`repo.begin_run(...)` 返回已提交的运行记录。会话关闭后仍可
查看输入、配方以及选定的加载位置和粒子选择。请保留运行 ID，稍后调用
`repo.get_run(run.id)` 查询最新状态。恢复中断的运行时，只能用该次运行固定的
确切版本回执完成关联。

与 `Database` 共用文件或服务器时，托管运行交给
[`Database.recover`](../database/REFERENCE.md) 恢复。独立仓库不能将这些运行
标为成功或失败。可凭固定回执检查待确认的版本，确认后才能将它关联到 ORM 运行。

## 对指定粒子族重复测量

如果快照包含暗物质粒子，可将以下代码放在上例的 `try` 代码块内，紧接在
`register_input` 调用之后。

```python
from pynbodyext.orm import SelectionSpec

root = repo.load_input(data.id)
selection = repo.register_selection(root, SelectionSpec.family("dm"))
recorded = repo.run_selection(ParamSum("mass"), selection.id, store_name="results")
```

记下 `selection.id` 即可重复同一项测量。每次运行都会重新加载根快照，并在复用结果前核对
选中的粒子。用 `SelectionSpec.indices([...])` 指定有序的根快照索引，或用
`SelectionSpec.filter(calculator)` 指定可重现的筛选器。
