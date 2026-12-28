# 在工作区定位改动

[English](locate.md) · [包职责](../../pynbodyext/AGENTS.zh-CN.md) · [科学契约](disclosure.zh-CN.md)

从仓库根目录运行 [locate.py](../../scripts/locate.py)。如果只知道能力或契约，先用英文关键词检索，再选择完整名称或工具 ID。

```sh
python scripts/locate.py --find "particle cache"
python scripts/locate.py calculator/AbundanceProfile
python scripts/locate.py calculator/SurfaceFlux
python scripts/locate.py surface_flux
python scripts/locate.py SavedResultRef --json
python scripts/locate.py TimelineView.cells_for_label
python scripts/locate.py post/image.smooth
python scripts/locate.py pynbodyext/database/study.py --limit 2
```

## 阅读和验证

1. 先看距离实现最近的 `AGENTS.md`、对应契约段落和指定源码行。行号包含首尾两行。可用依赖的完整名称继续查询。需要查阅安装包中的科学定义时，用工具 ID 和 `section="Notes"` 调用 `disclose`。
2. 先运行 `tests` 中的符号相关测试，再运行 `integration` 中匹配调用方或由局部指南链接的检查。确认测试断言覆盖哪些行为，为改动补充失败用例，并运行[仓库规定的检查](../../AGENTS.zh-CN.md)。
3. 文本默认每组显示四项。可用 `--limit` 调整预览数量。修改共享契约前用 `--json` 查看全部匹配。

## 证据范围

工具 ID、说明、角色和别名来自[发布目录](audit.zh-CN.md)。定义范围、直接依赖、指南链接和测试匹配来自当前工作区。尚未发布的符号可用完整定义路径查询。遇到模块和可调用对象同名时，用文件路径定位模块。修改公开元数据后刷新目录。

`callers` 提供显式导入位置（含再导出）、限定名称的使用位置和可能匹配的实例属性。[导入遍历](../../tests/import_graph.py)包含延迟导入，排除仅供类型检查的导入。仍需单独核对接收者类型、动态注册、间接调用和已保存的配方。测试建议依据文本命中和指南链接排序。没有命中不能证明没有调用方或测试覆盖。

共享契约变更需看 `--json` 并继续查询受影响的辅助函数。`consumers` 补充局部指南在符号旁明确链接的间接使用位置。
集成测试优先显示定义或角色旁的检查。需核实实际接收者和每种格式两端的序列化逻辑。
