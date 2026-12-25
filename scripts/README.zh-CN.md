# 仓库维护脚本

[English](README.md) · [维护指南](../AGENTS.zh-CN.md) · [科学计算性能对比](../benchmarks/README.zh-CN.md)

在仓库根目录用项目解释器运行。常用命令见 [Makefile](../Makefile)，
隔离环境的安装检查见[兼容性工作流](../.github/workflows/compatibility.yml)。

| 用途 | 对应文件 |
| --- | --- |
| 刷新发布元数据 | [依次更新或检查](refresh_disclosure.py)[按需导入和配方回放路径](refresh_routes.py)、[分箱查询的静态类型入口](refresh_query_types.py)、API 清单和随包目录。三个脚本均支持 `--check`。 |
| [审计 API](../docs/agent/audit.zh-CN.md) | [定义和成员](audit_api.py)、[分箱、图像和 Post 注册快照](audit_registries.py)、[章节与参数检查](disclosure_docs.py) |
| 发布[扁平目录](../docs/adr/0069-flat-disclosure.zh-CN.md) | 根据宿主声明、实现处的文档字符串和指南[构建随包资源](build_disclosure.py)。用 `python scripts/build_disclosure.py --audit-docs` 检查当前源码，输出 JSON 诊断，保留现有文件。 |
| 管理[工作项](../docs/README.zh-CN.md) | [分配编号](new_work_item.py)、[生成索引](render_index.py)、[检查配对](check_docs.py)、[归档](archive_work_item.py)。[work_items.py](work_items.py) 统一定义编号和文件查找规则。 |
| 构建和验证发行包 | 按核心版本[同步完整包元数据](sync_distribution_versions.py)，在检出目录外[检查 wheel 与安装结果](check_installation_artifacts.py)。 |
| 在 CI 中分析 SQLite | [记录 pytest 指标](ci_metrics.py)，在同一台机器上[对比两个版本](compare_sqlite_ci.py)或[对比日志模式](journal_ci.py)。 |
| 单独测量 SQLite 事务开销 | [benchmark_sqlite.py](benchmark_sqlite.py) 通过 `python -I -S` 运行，不导入项目包。 |

可运行的分析示例放在 [examples](../examples/README.zh-CN.md)，
两份源码之间的数值对比放在 [benchmarks/compare](../benchmarks/compare/)。
