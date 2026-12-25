# Repository maintenance scripts

[简体中文](README.zh-CN.md) · [Contributor guide](../AGENTS.md) · [Scientific benchmarks](../benchmarks/README.md)

Run scripts from the repository root with the project interpreter. See the [Makefile](../Makefile)
for the commands used by contributors and the [compatibility workflow](../.github/workflows/compatibility.yml)
for the isolated installation checks.

| Purpose | Files |
| --- | --- |
| Refresh release metadata | [Regenerate or check](refresh_disclosure.py) [lazy import and replay routes](refresh_routes.py), [typed bin query shortcuts](refresh_query_types.py), API inventories and the packaged catalogue in order. All three scripts accept `--check`. |
| [Audit APIs](../docs/agent/audit.md) and select a bar estimator | [Definitions and members](audit_api.py), [bin, image and Post operations](audit_registries.py), [offline selector](bar_discovery.py) |
| Manage [work items](../docs/README.md) | [Allocate an ID](new_work_item.py), [render the index](render_index.py), [validate pairs](check_docs.py), [archive](archive_work_item.py). [work_items.py](work_items.py) defines shared identity and file discovery rules. |
| Build and verify distributions | [Sync full metadata](sync_distribution_versions.py) from the core version. [Inspect wheels and test installations](check_installation_artifacts.py) outside the checkout. |
| Profile SQLite in CI | [Record pytest metrics](ci_metrics.py), [compare two revisions](compare_sqlite_ci.py) or [compare journal modes](journal_ci.py) on one runner. |
| Isolate SQLite transaction costs | [benchmark_sqlite.py](benchmark_sqlite.py) runs under `python -I -S` with no package imports. |

Keep runnable analyses in [examples](../examples/README.md). Put numerical comparisons of source trees in
[benchmarks/compare](../benchmarks/compare/).
