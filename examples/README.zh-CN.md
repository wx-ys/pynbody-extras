# 可运行示例

[English](README.md) · [安装](../README.zh-CN.md#安装) · [数据库指南](../docs/database.zh-CN.md)

安装完整开发环境后，在仓库根目录执行下列命令。每个示例都在临时目录生成
[四粒子快照](_snapshot.py)，并打印路径供检查，不需要下载模拟数据。

| 示例 | 运行后检查什么 |
| --- | --- |
| [save_results.py](save_results.py) | 保存 10 个太阳质量的总质量。重开 SQLite 数据库后，读取已保存的选择与晕测量，无需重新加载粒子。 |
| [follow_branch.py](follow_branch.py) | 导出 SubLink 演化史时保留快照 97 的缺口。两个批次复用同一个快照。 |
| [compare_galaxies.py](compare_galaxies.py) | 按红移对齐两条演化史，绘制并合树，测量合成星系与图像的形态。 |

```sh
uv run --no-sync python examples/save_results.py
uv run --no-sync python examples/follow_branch.py
uv run --no-sync python examples/compare_galaxies.py
```

三个脚本依次对应旧路径 `docs/database_quickstart.py`、`docs/branch_quickstart.py` 和
`docs/galaxy_quickstart.py`。示例中的成员关系和红移仅用于演示。
