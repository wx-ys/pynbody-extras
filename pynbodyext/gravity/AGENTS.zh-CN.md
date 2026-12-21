# 维护引力接口

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [用法](README.zh-CN.md)

- 快照适配共用 [`_prepare_gravity`](pyn_gravity.py)。在 [base.py](base.py) 处理树参数、缓存和原生调用。保留单次调用覆盖选项后的默认树配置。
- [依赖探测](../util/deps.py)区分扩展缺失和加载失败。两种情况都保留警告与失败原因，见[可用性测试](../../tests/test_native_availability.py)。
- 先用[单点质量测试](../../tests/test_pyn_gravity.py)核对单位和软化，再用[求解器测试](../../tests/test_gravity.py)比较直接求和与树近似，并核对[数组所有权](../../tests/test_gravity_views.py)。涉及 [C++ 求解器](../../cpp/gravity/)时按仓库约定记录决策、安排人工复核并运行 `make cpp-test`。
