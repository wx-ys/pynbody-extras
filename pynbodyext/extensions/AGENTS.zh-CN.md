# 维护科学扩展

[English](AGENTS.md) · [编写示例](README.zh-CN.md) · [上级指南](../AGENTS.zh-CN.md) · [ADR-067](../../docs/adr/0067-framework-boundaries.zh-CN.md)

1. 从所属宿主的具体接口模块导入。避免导入其他类别的扩展或计算器总入口。[分层检查](../../tests/test_package_layers_contract.py)也会检查函数内的导入。
2. 独立数值算法放在 [kernels](../kernels/AGENTS.zh-CN.md)，共用参数和数据源检查放在 [_shared](_shared/)，依赖实时粒子归属的计算放在[分箱测量](../calculate/bins/_measurements/)。列标识和数据转换使用[适配器](../calculate/bins/_adapters/)。
3. 包初始化文件不负责注册。[装配器](../_assembly.py)仅在六个宿主目录按名称排序导入直属的公开模块。独立计算器必须从具体模块显式导入。分箱模块可用本地无参数 `register()` 登记成组列，导入时不要再调用一遍。各类别内的操作名应唯一。不要将已保存的计算标识赋给定义不同的测量。
4. 验证[新进程与错误处理](../../tests/test_extension_discovery.py)、[分箱查询](../../tests/test_bin_providers.py)、[各类操作](../../tests/test_host_posts.py)、[计算器](../../tests/test_property_providers.py)和[数值算法](../../tests/test_numerical_kernels.py)。比较单位、轴、掩膜、无效值、当前公开入口、独立存档和配方标识。
5. 在每项注册实现处使用英文编写 [NumPy 风格的文档字符串](../../docs/agent/docstrings.zh-CN.md)。首句概括用途，`Parameters` 对应公开设置，然后写明 `Returns`、`Notes` 和可执行的 `Examples`。无设置的操作可省略 `Parameters`。成组生成的列可通过 [ColumnGroup](../calculate/bins/_column_docs.py) 共用样本与选区说明，在各自声明旁解释每个输出。
6. 运行 `python scripts/build_disclosure.py --audit-docs` 定位缺失的章节或不匹配的参数。在项目环境运行 `python scripts/refresh_disclosure.py`，检查生成内容，再用 `--check` 验证。运行[注册清单测试](../../tests/test_registry_audit.py)和[扁平目录测试](../../tests/test_flat_discovery.py)。

用 `Post.qualified()` 查看完整清单，避免不同类别的同名操作互相遮挡。
剖面操作可以用 `conditional_requires={"pattern_speed": ("pattern_speed2",)}` 声明条件依赖。
开启默认值为 False 的布尔设置时便会追加该列。执行与发布目录读取同一声明。

[发布目录](../../docs/adr/0069-flat-disclosure.zh-CN.md)按角色发现直属扩展模块中定义的公开计算器类。
中间基类可用私有名称，或在该类上声明 `__discover__ = False`。收录工具无需增加包级导出。
公开入口和配方回放使用[生成路由表](../_routes.py)中的受信任名称。已安装的读取器使用发布快照。
当前进程中新注册的操作只改变宿主的实时查询结果。

## 按角色验证

- `measurement` 用[显式导入与发现测试](../../tests/test_property_providers.py)。
- `postprocessor` 复用[源与重放契约](../../tests/test_postprocessors.py)和[发现测试](../../tests/test_property_providers.py)。
- `post` 声明需稳定操作编号与[宿主测试](../../tests/test_host_posts.py)。
