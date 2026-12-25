# 维护科学扩展

[English](AGENTS.md) · [编写示例](README.zh-CN.md) · [上级指南](../AGENTS.zh-CN.md) · [ADR-067](../../docs/adr/0067-framework-boundaries.zh-CN.md)

1. 从所属宿主的具体接口模块导入。避免导入其他类别的扩展或计算器总入口。[分层检查](../../tests/test_package_layers_contract.py)也会检查函数内的导入。
2. 独立数值算法放在 [kernels](../kernels/AGENTS.zh-CN.md)，共用参数和数据源检查放在 [_shared](_shared/)，依赖实时粒子归属的计算放在[分箱测量](../calculate/bins/_measurements/)。列标识和数据转换使用[适配器](../calculate/bins/_adapters/)。
3. 包初始化文件不负责注册。[装配器](../_assembly.py)仅在六个宿主目录按名称排序导入直属的公开模块。独立计算器必须从具体模块显式导入。分箱模块可用本地无参数 `register()` 登记成组列，导入时不要再调用一遍。各类别内的操作名应唯一。不要将已保存的计算标识赋给定义不同的测量。
4. 验证[新进程与错误处理](../../tests/test_extension_discovery.py)、[分箱查询](../../tests/test_bin_providers.py)、[各类操作](../../tests/test_host_posts.py)、[计算器](../../tests/test_property_providers.py)和[数值算法](../../tests/test_numerical_kernels.py)。比较单位、轴、掩膜、无效值、当前公开入口、独立存档和配方标识。
5. 给科学计算编写带有说明和可运行示例的文档字符串。遵循[离线文档规范](../../docs/agent/docstrings.md)。发布前在项目环境运行 `python scripts/refresh_disclosure.py`，检查生成的内容，再用 `--check` 验证。运行时的宿主发现独立于生成文件。内置配方回放和选定的公开入口使用[生成路由表](../_routes.py)中的受信任名称。

用 `Post.qualified()` 查看完整清单，避免不同类别的同名操作互相遮挡。要在扩展文件内为注册项提供说明，可以在文档字符串的 `Discovery` 小节中填写 `{"registration": "registry/derived/demo_populated"}`。缺少经核实的示例时，离线指南只能示范如何检查声明，无法推断科学含义。
