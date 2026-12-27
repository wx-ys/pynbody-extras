# FEAT-0054 · 加速体采样、投影与前景消光下的星光合成

[English](en.md) · [架构决定](../../adr/0043-volume-kernels-and-image-views.md) · [验证](handoff.md)

## 目标

加速 [#92](https://github.com/wx-ys/pynbody-extras/pull/92) 到 #95 引入的体渲染流程中反复执行的数值计算。
说明这些流程与带类型分箱、配方回放及图像处理约定的衔接。

## 验收标准

- [x] 使用可选 C++ 内核计算有序弦段中点、线性场采样和标量积分，保持周期映像、限幅梯度、缺失场值与正权重语义。
- [x] 对两类体数据使用 C++ 累积受前景消光的星光，检查部分弦段、三波段尘埃和空射线。
- [x] 加速两类体数据共用的大批量气体传递计算，对照混合窗、吸收、掩码、零值、单位转换和非法权重。
- [x] 未安装扩展或使用旧版扩展时保留 NumPy 路径，验证数值一致性、非法输入、顺序及分批不变性。
- [x] 验证并说明与 Bin2D、Bin3D 及 ImagePost 的关系，涵盖脱离快照后的结果、单位和像素轴序。
- [x] 按任意顺序导入两个包后都可使用 post 视图，保持绘图依赖延迟加载。在粒子分箱且原单位丢失前，拒绝与坐标单位不一致的显式笛卡尔边界。
- [x] 在冻结投影配方前检查相机参数的掩码，允许使用与 Camera 一致的标量长度单位。
- [x] 对比代表性负载的性能，完成仓库检查和全量测试。

## 范围

保持公开科学模型、配方标识与可选依赖稳定。Python 负责相机、单位、传递函数定义和输出适配。

## 结果

[指南](../../volume_rendering.zh-CN.md#衔接-bin2dbin3d-和-imagepost)演示直接二维分箱和三维投影配方。
加载 calculate 后，直接 Voronoi 投影可使用同一套图像操作。空间索引与 RGB 帧仍独立于可移植的分箱配方。
若历史测量的显式边界单位有误，需要更正后重算。详见 [AGORA 基准](../../../benchmarks/compare/volume.py)
和[数值检查](handoff.md)。[PR #96](https://github.com/wx-ys/pynbody-extras/pull/96)
已合并为 `baaba7c`。后续的 [FEAT-0055](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0055/zh-CN.md) 继续扩展配方与存储接口。
