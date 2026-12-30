# 维护数值成像层

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [用法](README.zh-CN.md) · [绘图](../plot/AGENTS.zh-CN.md)

先读 [ADR-056](../../docs/adr/0056-simulation-imaging-and-figures.zh-CN.md)。
这里维护测量值与数值算法。[分箱层](../calculate/bins/AGENTS.zh-CN.md)负责查询、Post 和 Plan，
[viz](../viz/AGENTS.zh-CN.md) 负责场景和观测适配。

- [ImageData](image/data.py) 负责把带类型的 `(x, y)` 分箱转换为 `[y, x]` 数组。掩码和其他场使用[对齐函数](image/_arrays.py)，保留单位换算上下文和显式边界。见[方向测试](../../tests/test_plot_image_bins.py)和[图像约定](../plot/image/REFERENCE.zh-CN.md)。
- [检出校准](photometry/_calibration.py)和[重采样](photometry/_bootstrap.py)共用[实验流程](photometry/experiments.py)。修改噪声、失败处理或阈值前看 [ADR-091](../../docs/adr/0091-photometric-calibration.zh-CN.md)，分别运行[科学和性能验收](../../benchmarks/photometric_validation.zh-CN.md)。
- [二维光度拟合](photometry/_fit.py)与[渲染](photometry/_render.py)共用[轮廓](photometry/_profiles.py)和[像素积分](photometry/_grid.py)。[结果](photometry/result.py)可脱离求解器读取。修改定义前看 [ADR-084](../../docs/adr/0084-photometric-decomposition.zh-CN.md) 和[测试入口](../../tests/README.zh-CN.md)。
- 只维护一份[操作注册表](image/ops.py)。先完成类型注册，再[通知图像层已就绪](image/__init__.py)。用[归属测试](../../tests/test_plot_image_ownership.py)验证两种导入顺序和 `image.post`。
- [相机](../util/camera.py)定义探测器。[共用射线遍历](volume/_observation.py)、[统计汇总](volume/_reduce.py)和[传递函数](volume/transfer.py)需区分各场的有效路径、线性波段、覆盖率和透射率。检查[射线复用](../../tests/test_viz_shared_rays.py)与[体渲染导入和回放](../../tests/test_imaging_volume_boundary.py)。
- [配准函数](registration.py)按各图自身的宇宙学参数换算单位。仅凭形状相同无法确定参考系相同。
- 运行时不导入 `calculate` 和 `viz`。唯一允许在运行时导入 `plot` 的位置是[显示视图](_display.py)按需调用[绘图适配器](../plot/_adapters.py)的地方。数值处理和 RGB 三元组回放不加载 Matplotlib。检查[包分层](../../tests/test_package_layers_contract.py)和[新进程导入](../../tests/test_imaging_boundaries.py)。
