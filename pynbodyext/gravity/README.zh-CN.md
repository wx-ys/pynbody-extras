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

粒子组有重叠时，参见[引力矩指南](../../docs/torque.zh-CN.md)。在底层，
`Gravity.direct_accelerations` 和 `Gravity.tree_accelerations` 接收显式目标位置及
可选的 `source_indices`、`target_softening` 数组。索引 −1 表示外部测点。
若指定匹配行，其坐标必须与目标完全相同，且只跳过该行。同时提供目标和源的
软化长度就会对每对粒子取较大值。直接求和还可用 `box_size` 计算最小镜像间距。
此处所有长度须使用同一数值单位，底层求解器的结果尚未乘以引力常数。

软化长度和 `theta` 必须有限且非负。零质量示踪粒子不产生引力。位置重合的不同
粒子若配对软化为零，有质量的源会产生发散的势和未定义的加速度。请显式匹配
同一粒子以排除自作用。目标位置或长度需要换算单位时，快照接口会先提升精度。
原始数组本身仍须有足够精度才能分辨近邻。

计算加速度和势时，若目标在每个轴上距节点几何中心均不超过边长的 0.6 倍，
就展开该节点。边长与绕质心的源包围半径取较大者做开角检验，实际使用的
`theta` 上限为 1。样条核要求节点最近侧也在支撑半径之外。Plummer 核的导数
保留软化长度。混合长度会加入质量加权修正，长度离散程度或与空间尺度的耦合
较大时继续展开。默认阶数还计入长度与位置的相关性。请与直接求和对比并改变
`theta` 做收敛检验，尤其是在混合软化情况下。受影响的大开角、软化或单位换算
结果应从原始输入重算。参见 [ADR-075](../../docs/adr/0075-angular-momentum.zh-CN.md)。

若导入时收到 `NativeExtensionWarning`，先检查 `GRAVITY_NATIVE_AVAILABLE`
和[原生扩展构建说明](../../README.zh-CN.md#安装)。
