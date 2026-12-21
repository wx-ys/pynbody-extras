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
