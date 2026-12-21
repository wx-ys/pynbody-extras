# 维护坐标变换

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [用法](README.zh-CN.md)

- 在 `prepare_params` 检查无效方向等条件，再由 `build_handle(sim, target, params)` 改变目标并返回可恢复句柄。区分求参数的输入与实际变换目标。
- [运行时](../calculate/runtime/transform_scope.py)管理句柄的逆序恢复。遵守 [ADR-022](../../docs/adr/0022-pipeline-transform-scopes.md)，保留调用前已有的变换。恢复失败时停止后续分支。显式 `NEVER` 保留修改。
- 修改回绕时检查[周期边界、偏移类型与逆变换](../../tests/test_transforms_wrap.py)。修改作用域时用[分支测试](../../tests/test_pipeline_branch_scopes.py)核对输出顺序、异常路径和借用数组，用[坐标系回放测试](../../tests/test_member_frames.py)核对历史选择。
