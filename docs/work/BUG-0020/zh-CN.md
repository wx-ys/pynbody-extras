# BUG-0020 · 让线性色限同时作用于图元和色条

[English](en.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 复现

用 `ImageData(np.array([[-1., 2.], [3., 8.]]), extent=(0, 2, 0, 2))`，设置 `colorbar=True`。分别传入 `symmetric=True`、`vmin=-3, vmax=4` 或仅 `vmin=-3`，`display.draw`、`imshow`、`pcolormesh` 的图元和色条范围均为 (−1, 8)。显式 `Normalize(-3, 4)` 和范围为 1 到 5 的对数显示正常。

## 验收与验证

- [x] 先用失败断言验证三个入口的图元和色条均应采用明确指定的 (−3, 4)，再覆盖共享坐标轴与不等宽网格。
- [x] 改动组合参数前明确显式 norm、单侧限制与对称显示的优先级。
- [x] 核对 `plot/image/display.py` 中的对称范围、对数刻度、等值线层级和已有错误条件。

## 结果

每次绘图只解析一次刻度。显式提供的线性 Normalize 实例控制范围。其余情况下，显式上下限优先于对称显示，单侧缺省时由有效像素确定另一侧。对称显示按有限值的最大绝对值取界。图元与色条使用相同刻度。

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) 已合并。图元和色条的线性色限测试通过。命名色标另见 [TASK-0007](../TASK-0007/zh-CN.md)。 [验证记录](handoff.md)
