# BUG-0018 · 让引力树使用调用者指定的参数

[English](en.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 复现

用 `p = np.random.default_rng(3).normal(size=(64, 3))` 和 `m = np.ones(64)` 构造 `Gravity(p, m, leaf_capacity=63, multipole_order=1)`。在 `theta=0.7, threads=1` 下调用 `tree_potentials` 与 `tree_accelerations`，方法端省略参数时实际按 8 和 3 建树。在方法端显式传入 63 和 1 后，势和加速度原始值的最大绝对差分别为 0.001692214 和 0.004158083。快照接口也会丢失这两个参数。

## 验收与验证

- [x] 先在 `tests/test_pyn_gravity.py` 用失败测试检查两个快照接口实际建树的参数，覆盖全部省略、仅构造器、仅方法、两者冲突及连续调用。
- [x] 变更数值前确认参数优先级和历史测量的区分方式。
- [x] 对照直接求和与树算法的收敛性，检查自身和外部目标、单位与默认结果。上面的差值只用于复现，不能作为容差。

## 结果

树方法按参数分别继承构造器配置。显式传参只覆盖本次调用，不改变缓存树。默认配置仍为 8 和 3。建议对曾经通过受影响路径指定非默认参数的测量重新计算，同时记录实际参数和代码版本。已有文件保持原状。

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) 已合并。构造参数和单次调用参数的树引力测试通过。 [验证记录](handoff.md)
