# 引力势与加速度

[包导航](../README.md) · [维护指引](AGENTS.md)

如已构建可选的 `pynbodyext._native` 扩展，可在带 `pos` 和 `mass` 单位的
快照 `sim` 上用树算法求势和加速度。

```python
from pynbodyext.gravity import calculate_acceleration, calculate_potential

phi = calculate_potential(sim, method="tree", theta=0.7)
acc = calculate_acceleration(sim, method="tree", theta=0.7)
```

默认在源粒子处求值。用 `positions=` 传入形状为 `(M, 3)` 的目标坐标。
[快照接口](pyn_gravity.py)将带单位的目标坐标和软化长度换算到源位置单位，
输出单位分别为 km²/s² 和 km/s²。小样本可用 `method="direct"` 做对照。

要复用同一组源数组建立的树，使用 [Gravity](base.py)。
若导入时收到 `NativeExtensionWarning`，先检查 `GRAVITY_NATIVE_AVAILABLE`
和[原生扩展构建说明](../../README.md#installation)。
