# 维护科学扩展

[English](AGENTS.md) · [编写示例](README.zh-CN.md) · [上级指南](../AGENTS.zh-CN.md) · [ADR-066](../../docs/adr/0066-explicit-calculators.zh-CN.md)

1. 扩展从所属框架的具体接口模块导入。数据转换放在[适配器](../calculate/bins/_adapters/)，跨框架的数值函数放在[测量辅助模块](../calculate/bins/_measurements/)、[成像](../imaging/)或[工具](../util/)。避免导入其他类别的扩展或计算器总入口。[分层检查](../../tests/test_package_layers_contract.py)也会检查函数内的导入。
2. 包初始化文件不负责注册。[装配器](../_assembly.py)仅在六个宿主目录按名称排序导入直属的公开模块。独立计算器必须从具体模块显式导入。不同计算器共用的验证和算法放在[共享模块](_shared/)。分箱模块可以定义本地无参数 `register()` 登记成组列，导入时不要再调用一遍。类内操作名应唯一。不要将已保存的计算标识赋给定义不同的测量。
3. 验证[新进程与错误处理](../../tests/test_extension_discovery.py)、[分箱查询](../../tests/test_bin_providers.py)、[各类操作](../../tests/test_host_posts.py)和[计算器](../../tests/test_property_providers.py)。比较单位、轴、掩膜、无效值、历史导入、独立存档和配方标识。
4. 给科学计算编写带有说明和可运行示例的文档字符串。遵循[离线文档规范](../../docs/agent/docstrings.md)。发布前在项目环境运行 `python scripts/refresh_disclosure.py`，检查生成的内容，再用 `--check` 验证。运行时的宿主发现独立于生成文件。内置配方回放和旧名称按[生成的路由表](../_routes.py)查找，只接受已知标识。

用 `Post.qualified()` 查看完整清单，避免不同类别的同名操作互相遮挡。要在扩展文件内为注册项提供说明，可以在文档字符串的 `Discovery` 小节中填写 `{"registration": "registry/derived/demo_populated"}`。缺少经核实的示例时，离线指南只能示范如何检查声明，无法推断科学含义。
