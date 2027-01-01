# 数组、依赖探测与性能分析

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

[数组工具](arrays.py)通过 `sim[name]` 读取已存储的字段和按需派生的字段。
用 `get_array(sim, "smooth")` 获取数值，用 `has_array` 检查字段是否可用。
仅检查 `sim.keys()` 会漏掉派生字段。

匹配粒子或示踪粒子时，参考列表中的 ID 必须唯一。返回的两组行号分别对应参考列表和
查询列表，保留查询顺序和重复项，跳过未匹配项。

```python
from pynbodyext.util.arrays import match_ids

i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
assert i.tolist() == [2, 0, 2] and j.tolist() == [0, 2, 3]
```

- [camera.py](camera.py) 的 `orientation_basis(normal, north=None)` 返回单位法向量和水平、竖直方向，投影、力矩和圆轨道共用同一平面约定。`alignment_basis(normal, up=None)` 为 `AlignVec` 和已存恒星谐波沿用原有的盘面方向。
- [deps.py](deps.py) 的 `native_import_error()` 返回本地扩展导入异常，成功时返回 `None`。失败时用 `native_unavailable_reason()` 区分未构建和加载失败。`require_native_symbol(name)` 会确认当前构建是否提供所选算法需要的绑定，缺少时提示重建。
- [_integers.py](_integers.py) 校验计数和索引。用 `check_integer` 保留配方的标量类型，需要 Python 整数时用 `as_integer`。二者都接受 Python 和 NumPy 整数，拒绝布尔值、时间间隔和浮点数。
- [_type.py](_type.py) 提供共用类型别名、注解名称和类路径解析。
- [perf.py](perf.py) 通过 `profile_block` 和 `PerfStats` 测量耗时和内存。
- [default.mplstyle](default.mplstyle) 定义项目的 Matplotlib 绘图样式。

[粒子场](_particle_fields.py) 使用快照的单位上下文换算与粒子对齐的标量场。输入 ID、模拟标记和实测矢量用 `stored_field`，它先检查是否已经缓存派生结果，读取时还会关闭隐式派生。测量若也接受[局部气体定义](../snapshots/README.zh-CN.md)，用 `particle_field`。允许任意原生派生时直接索引快照。按需副本会从自身输入重新推导已缓存的配方，使用期间保持源快照不变。

[SPH 弦积分](_sph_chords.py) 为单条视线和相机裁剪有限射线。两个内部工具均不接收计算器或显示设置。

单条射线的数值归约可使用 [`ray_sum(path, values, mean=False)`](rays.py)。先剔除缺失样本，再传入长度相同的两个一维数组，逐项给出有限且为正的弦段长度和单位一致的场值。`mean=True` 返回路径加权均值，空射线返回 NaN。该共用函数能保留可表示乘积中异号抵消后的小量。
