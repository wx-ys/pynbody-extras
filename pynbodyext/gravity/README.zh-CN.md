# 引力势与加速度

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

可复用的势展开和使用同一测试粒子接口的物理单位直接求和基准见
[引力势拟合与轨道](../../docs/orbits.zh-CN.md)。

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

共动坐标的长度换算使用源快照的尺度因子和哈勃参数。传入物理坐标
`SimArray([[3., 0., 0.]], "kpc")` 时无需绑定快照。
树算法允许的额外选项为 `theta`、`leaf_capacity`、`multipole_order`。
未知选项会触发 `TypeError`，并指明出错的参数名。

要复用同一组源数组建立的树，使用 [Gravity](base.py)。
可复用求解器在构造时保存位置、质量、软化长度的独立副本。修改原数组后，
如需使用新数据，请重新构造求解器。单次快照计算和目标点查询可以直接读取传入的数组。
在调用结束前，请勿从其他线程修改或重新分配这些数组。
有关精度、步长及缓存边界，见 [ADR-038](../../docs/adr/0038-native-array-ownership.md)。

若导入时收到 `NativeExtensionWarning`，先检查 `GRAVITY_NATIVE_AVAILABLE`
和[原生扩展构建说明](../../README.zh-CN.md#安装)。
