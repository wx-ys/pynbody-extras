# BUG-0021 · 容忍惯量矩阵舍入误差并支持公开接口的延迟类型解析

[English](en.md) · [验证记录](handoff.md) · [星系测量](../FEAT-0031/zh-CN.md)

## 复现方式

惯量矩阵上下三角的对应元素只相差一个浮点步长时，原实现抛出 `ValueError: Expected a finite, real, symmetric 3 by 3 tensor.`。
单独解析 `StudyTable.align_redshift` 会抛出 `NameError: name 'Mapping' is not defined`。自动生成的构造函数还会继承子类模块中找不到的类型名。

```python
from typing import get_type_hints

import numpy as np
from pynbody.array import SimArray
from pynbodyext import StudyTable
from pynbodyext.properties import InertiaTensor, PrincipalAxes

a = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=np.float32)
a[0, 1] = np.nextafter(a[0, 1], np.float32(2))
moments, axes = PrincipalAxes(source=InertiaTensor()).process(SimArray(a, "Msol kpc^2"))
np.testing.assert_allclose(moments, [0, 2, 2], rtol=1e-7)
assert get_type_hints(StudyTable.align_redshift)["other"] is StudyTable
assert "source" in get_type_hints(PrincipalAxes.__init__)
```

## 验收标准

- [x] 分解前对上下三角中仅有舍入误差的元素取平均。保留原数组、原单位和右手坐标系，覆盖单精度、双精度、极小和极大尺度以及零主惯量。
- [x] 拒绝明显不对称、维度错误、非有限值和明显的负主惯量。整数矩阵先精确比较，再转双精度。
- [x] 用标准库 `typing.get_type_hints` 直接解析红移对齐、粒子分批、惯量和流量计算器、ID 匹配、图像形态及并合树接口，覆盖继承的计算器字段和自动生成的构造函数。
- [x] 用独立进程检查首次导入。读取离线表格无需数据库，解析布局无需 Matplotlib 坐标轴。绘图注解能解析出真实的 `Axes` 类，同时保持 pyplot 延迟加载。

## 设计决定

浮点矩阵允许的最大偏差为输入精度的机器 epsilon 乘以 8，再乘以矩阵元素绝对值的最大值。先归一化再比较，避免相减溢出。固定的绝对容差容易放过数值很小但明显不对称的矩阵。三阶矩阵每行最多有两个非对角项，每项修正量为对应差值的一半。把这一实际偏差上界计入特征值求解的舍入容差，只将误差范围内的微小负主惯量归零。严格对称矩阵沿用原有负值判定。

让运行时反射可以访问下层已加载的类型，按需解析循环引用或加载成本高的类型。图像包在视图初始化后注册自身类型。绘图层用只读协议描述所需的三种树操作，保持[依赖边界](../TASK-0007/zh-CN.md)。计算器执行方式、签名身份、持久化和可选依赖要求保持不变。

## 范围

修复覆盖上述接口。其他涉及分箱和图形对象的图像操作继续使用 `pynbodyext.plot.image.resolve_type_hints`。

## 结果

惯量检查容许零附近的舍入误差，公开接口的延迟类型标注可解析，无需提前导入绘图库。

[PR #67](https://github.com/wx-ys/pynbody-extras/pull/67) 于 2026-12-17 合并（`66e8529`）。[验证记录](handoff.md)
