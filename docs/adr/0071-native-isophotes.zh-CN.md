# ADR-071 · 在图像层拟合径向等光度线

[English](0071-native-isophotes.md) · [FEAT-0080](../work/FEAT-0080/zh-CN.md) · [使用指南](../isophotes.zh-CN.md)

提请人工审查。沿用[图像归属](0056-simulation-imaging-and-figures.zh-CN.md)及
[原生数组生命周期](0038-native-array-ownership.md)约定。

已有阈值操作描述一个区域。径向拟合需要对密集采样点反复迭代，并使用前一环的几何参数。
为此新增独立的 Post 标识 `image.fit_isophotes`。适配器冻结掩码和半径。
ImageData 负责掩码对齐、坐标及单位换算。结果由可移植数组组成，现有存储可直接读取，
无需再次执行求解器。

每条剖面只调用一次现有 C++17 扩展。同步借用对齐的输入数组，向外和向内拟合时
释放 GIL，返回独立的结果列。仅在实际执行且缺少绑定时抛出 ImportError。
额外维护 Python 实现或在运行时安装 Photutils 会增加第二套求解器及数值语义选择问题。

参考 [Photutils 极角法](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)，
保留探测器坐标系，包括非均匀像素中心。仅由收敛的环为下一环提供初值。
保留失败行及其原因，使不同图像的径向选择保持对齐。记录与参考实现的差异，
并用解析图像独立验证拟合结果。

## 剖面类型修订

用户要求返回径向序列对象并给出误差估计。图像 Post 升至版本 2，区分新结果与原型字典。
保留按名称读列。按整数索引及迭代得到单环，切片及布尔掩码选择得到剖面。
沿用延迟加载的可视化值工厂，从数值列与保留的采样坐标恢复两种类型，读取时无需原图和原生扩展。
保留将 y 坐标换回原始探测器坐标系绘图所需的比例。由原生最小二乘求解器传播误差，
无法估计的不确定性用 NaN 表示。
