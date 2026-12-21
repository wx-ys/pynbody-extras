# 维护执行过程

[English](AGENTS.md) · [计算器约定](../AGENTS.zh-CN.md) · [执行路径](README.zh-CN.md)

- [engine.py](engine.py) 负责创建和调用执行器。[persistence.py](persistence.py) 只处理输入捕获、粒子索引校验和重叠计算。保持单向依赖，见 [ADR-032](../../../docs/adr/0032-flat-packages-and-sql-backends.md)。
- 直接使用 `EvalEngine` 默认按进程内对象标识区分输入。高层运行默认尝试 [snapshot_identity](sim_identity.py)，显式临时存储保留会话身份。部分加载的文件须防止被识别为完整快照。
- 改动执行入口时检查[输入捕获与快照生命周期](../../../tests/test_database.py)、[缓存复用](../../../tests/test_store_reuse.py)和[运行时异常策略](../../../tests/test_calculate_runtime.py)。执行器向 `run` 传入 `_saved_input`，并在结果上记录 `_save_input`。改动变换栈时覆盖[嵌套分支与恢复失败](../../../tests/test_pipeline_branch_scopes.py)。

在 [options.py](options.py) 统一声明运行选项，并检查[公开参数契约](../../../tests/test_calculate_contract.py)。
输入定位规则见 [sim_identity.py](sim_identity.py)，自定义快照标识见 [logical_identity.py](logical_identity.py)。
