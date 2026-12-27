# FEAT-0051 · 加速有序渲染、直接追踪 Voronoi 单元并制作相机轨迹动画

[English](en.md) · [架构决定](../../adr/0040-voronoi-and-animation.md) · [验证](handoff.md)

## 目标

在 [FEAT-0050](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0050/zh-CN.md) 上复用 Camera、TransferFunction、ImageData
和 RenderResult。保留原生扩展的可选性，同时支持笛卡尔沉积场和 AREPO 生成点上的分片常数场。

## 验收标准

- [x] 用可选 C++ 内核加速笛卡尔有序穿格和发射合成。对照 NumPy，检查旧扩展和非法输入。
- [x] 直接从生成点追踪有限长度 Voronoi 射线，显式处理周期映像，验证长度、掩码、单位、反向、薄单元和独立积分。
- [x] 提供可重复使用的 CameraPath，支持自定义和环绕轨迹。逐帧输出，方向连续、显示参数固定，循环不重复终点。
- [x] 用真实 AGORA 和宇宙学 AREPO 快照验证，提供可复现的动画。
- [x] 检查类型、文档、原生代码和 Python 全量测试。

## 范围

使用单个快照。暂不涉及时间插值、梯度重建、原始网格连接恢复或经过物理标定的谱线输运。视频编码放在示例层。

## 结果

[PR #93](https://github.com/wx-ys/pynbody-extras/pull/93) 于 2026-12-22 合并（`325b64a`）。[验证记录](handoff.md)

[指南](../../volume_rendering.zh-CN.md)演示直接投影及逐帧生成轨迹。
[示例](../../../examples/animate_volume.py)使用 AGORA 全部气体生成点和固定的密度着色窗。
[验证记录](handoff.md)包含独立积分、本机基准条件和平台限制。
