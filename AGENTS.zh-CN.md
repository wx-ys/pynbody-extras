# 仓库维护指南

[English](AGENTS.md) · [包维护导航](pynbodyext/AGENTS.zh-CN.md) · [仓库地图](README.zh-CN.md#仓库地图)

每次任务从这里开始。`AGENTS.md`、`README.md`、源码介绍和默认指南使用英文。
中文译本使用同目录下的 `*.zh-CN.md`，两种版本相互链接并同步更新。

## 修改前的阅读顺序

1. 阅读 [CONTEXT.zh-CN.md](CONTEXT.zh-CN.md)，了解共享术语和架构约束。议题、测试和拉取请求沿用其中的术语。
2. 从[工作项索引](docs/work/INDEX.md)定位任务，阅读 `meta.json`、`en.md`、`zh-CN.md` 和 `handoff.md` 的最新记录。新增任务遵循[工作项流程](docs/README.zh-CN.md)。
3. 阅读对应测试，确认公开接口的行为契约。
4. 按[包维护导航](pynbodyext/AGENTS.zh-CN.md)进入要修改的目录，阅读其中链接的契约。涉及原生代码时另读 [C++ 指南](cpp/README.zh-CN.md)。

## 环境与检查

使用 uv 管理的 `.venv`，禁止全局安装项目依赖。在仓库根目录运行命令。
[pytest 夹具](tests/conftest.py)从根目录定位 `testdata/`，仅数据测试需要下载数据。

| 命令 | 用途 |
| --- | --- |
| `make setup` | 安装指定的 Python、工作区全部可选依赖和 Git 钩子 |
| `make check` | 检查发行包元数据、锁文件、Ruff、mypy、快速测试与文档 |
| `make test` | 排除带 `data` 和 `slow` 标记的测试 |
| `make test-data` / `make test-all` | 仅运行数据测试或运行全量测试，首次下载约 1.1 GB |
| `make cpp-test` | 用 g++ 运行原生引力测试 |
| `make format` | 用 Ruff 格式化 `pynbodyext/` |
| `make docs-index` / `make docs-check` | 重新生成工作项索引，或校验双语配对、元数据与索引 |
| `make work-item TYPE=bug TITLE_EN="..." TITLE_ZH="..."` | 分配未用过的编号并创建双语规格 |
| `make archive-item ID=BUG-0001` | 保留期结束后归档已完成的任务 |

Windows 的 UTF-8 和 uv 设置见[安装指南](README.zh-CN.md#安装)。
没有 Make 时按 [Makefile](Makefile) 逐条执行，用 `uv run --no-sync python` 代替 `$(PY)`。
导航变更可用 `python -m pytest tests/test_package_guides.py` 检查。

## 工作流

1. 从标为 `ready-for-agent` 的 GitHub 议题或明确需求的规格开始。
2. 把验收条件写成失败测试，运行并确认失败原因符合预期。
3. 做使测试通过的最小改动，保留原有测试。需求有变化时先更新规格或 ADR，并在 PR 中说明。
4. 运行 `make check`。变更数据路径、原生代码或公开行为时，另运行 `make test-all`。
5. 同步更新工作项的两份规格，设置 `meta.json.status`，追加 `handoff.md` 并重新生成索引。按模板创建 PR，附上测试从失败到通过的证据。
6. `done` 工作项在保留期结束后才能归档。历史记录应链接至最后一个仍含完整工作项的提交。

GitHub Issues 使用 `needs-triage`、`needs-info`、`ready-for-agent`、`ready-for-human` 和 `wontfix` 标签。

## 约束

- 涉及 `pynbodyext/calculate/`、`cpp/` 或导入层级的架构变更需要记录决策并由人工复核。架构归属不明确时先询问。
- 禁止为通过测试而修改测试。没有明确的需求变化，不得删除或跳过失败测试。
- 不提交 `testdata/`、`.venv/`、`build/`、`dist/`、覆盖率产物或密钥。
- 工作项保留 `en.md` 和 `zh-CN.md` 配对，人工核对翻译质量。保留自动生成的双语索引和只追加的交接日志。编号即使已归档也不得重复使用。
- 新增依赖时同时更新 `pyproject.toml` 和 `uv.lock`。
