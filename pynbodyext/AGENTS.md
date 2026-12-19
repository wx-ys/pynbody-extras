# 先选变更归属

按[仓库工作流](../AGENTS.md)读完通用约定后，进入本次修改涉及的目录。
[包导航](README.md)面向使用者，下面的链接给出维护边界和最小验证集。

- 计算器、分箱、运行时与内存存储见[计算](calculate/AGENTS.md)。增加具体算法先看[物理量](properties/AGENTS.md)、[筛选](filters/AGENTS.md)或[变换](transforms/AGENTS.md)。
- 持久化流程见[Database](database/AGENTS.md)，关系映射见[ORM](orm/AGENTS.md)，引擎与方言见[SQL](sql/AGENTS.md)。
- 图像、引力和依赖探测分别见[绘图](plot/AGENTS.md)、[引力](gravity/AGENTS.md)、[通用工具](util/AGENTS.md)。
- 树文件列校验由 [_sublink_io.py](_sublink_io.py) 负责，指针遍历在 [sublink.py](sublink.py)。运行 [IO 测试](../tests/test_sublink_io.py)与[拓扑测试](../tests/test_sublink.py)，保持直接导入时不加载计算器。

新增依赖边先看[分层契约](../tests/test_package_layers_contract.py)。
用 `python tests/import_graph.py --cycles` 和 `--eager --cycles` 对比延迟导入与启动导入。
根包只延迟导出 `Database` 和 `StudyTable`。更新指南后运行 `python -m pytest tests/test_package_guides.py`。
