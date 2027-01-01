# 坐标变换

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

在带位置、速度和质量单位的快照 `sim` 上，在同一质心参考系中测量惯量张量和角动量。
`AngMomVec` 会检查角动量方向是否有定义，因此这个例子要求该参考系中的总角动量非零。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import AngMomVec, InertiaTensor
from pynbodyext.transforms import ShiftPosTo, ShiftVelTo

frame = ShiftPosTo("com").then(ShiftVelTo("com"))
measure = Pipeline({"I": InertiaTensor(), "L": AngMomVec()}).transform(frame)
values = measure(sim)
```

`then` 按声明顺序执行。[平移](shift.py)可使用计算得到的中心或显式向量。
若粒子跨越周期边界，可先用 [WrapBox](wrap.py) 回绕。要将非零向量对准
z 轴，使用 [AlignVec](rotate.py)。

`AlignVec` 旋转已有的 `pos`、`vel`、`acc`、`B`、`Acceleration`、`MagneticField` 和
`CenterOfMass`。用 `AlignVec(direction, extra_vectors=("flow",))` 声明额外空间向量。
延迟加载和筛选回放沿用同一组名称。元素丰度和编号列保持原顺序。
详见 [ADR-096](../../docs/adr/0096-measurement-boundaries.zh-CN.md)。

每次测量退出时默认撤销可逆变换。用 `revert=False` 显式保留绑定的变换。临时平移和旋转保留受影响的粒子行，防止逆运算的舍入抹掉粒子间距。详见[参考系责任和内存开销](../../docs/adr/0093-measurement-frames.zh-CN.md)。只想旋转一个输出时，将变换绑定到该输出。
单独执行 `handle = WrapBox()(sim)` 会留下活动变换，使用完需调用 `handle.revert()`。
