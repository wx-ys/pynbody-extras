# 仓库开发指南

[English](AGENTS.md) · [职责地图](pynbodyext/AGENTS.zh-CN.md) · [检查命令](Makefile)

1. 从规格或就绪议题开始。阅读[公共契约](CONTEXT.zh-CN.md)对应行和[待办项](docs/work/INDEX.md)的元数据、双语规格及最后一次交接。新工作遵循[工作流程](docs/README.zh-CN.md)，使用独立分支和工作树。
2. 运行 `python scripts/locate.py SYMBOL` 或[按能力查询](docs/agent/locate.zh-CN.md)。阅读局部指南、适用契约与测试。原生代码另读 [C++ 指南](cpp/README.zh-CN.md)。
3. 先复现失败，再修改负责该行为的声明和测试。保留科学定义、单位、有效性、配方身份和固定结果。需求变化先更新规格。计算器、原生代码和导入架构变更需要决策记录与人工审核。
4. 先跑局部测试，再跑[集成检查](tests/README.zh-CN.md)和 `make check`。数据、原生代码或公开行为变化另跑 `make test-all`。保留失败测试，在 PR 中说明前后结果与限制。
5. 更新双语工作项，追加交接，运行 `make docs-index`。完成前提炼长期知识。编号永不复用。集成后重新生成共享产物。

在根目录使用托管的 `.venv`。运行 `make setup` 或 `uv sync --locked --all-packages --all-extras`。
没有 Make 时用 `uv run --no-sync python` 执行[等价命令](Makefile)。
英文指南与 `*.zh-CN.md` 同步。源码用英文介绍。依赖元数据与锁文件同步更新。密钥、构建产物、数据和环境不入库。
