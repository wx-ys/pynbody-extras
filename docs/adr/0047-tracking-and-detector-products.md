# ADR-047 · Tracking and detector products

Original proposal / 原提案 · [FEAT-0058](../work/FEAT-0058/en.md) · Implementation merged / 实现已合并 · [PR #100](https://github.com/wx-ys/pynbody-extras/pull/100)

Keep the physical time scheduler and existing CameraPath storage. Interpolate physical camera poses into ordinary cameras. Source adapters in viz join explicit object identities, physical times and positions before constructing a path. Expose missing intervals. Never use a display blend as a galaxy measurement.

New projections own their ray directions, solid angles and pixel validity. Preserve historical orthographic and perspective settings. Mask invalid pixels before returning scientific or display products. Tiling subdivides detector coordinates, leaving gas sites and their acceleration index intact. Project stars globally before assigning them to detector tiles. Use a single HDF5 writer with a completion bitmap. Validate source, camera, observation settings and layout before resuming.

Diagnostics consume the same physical geometry, ray tracing and reconstructed fields. Pixel outlines are discrete boundaries. Inverse distance weighting is a point-sampling diagnostic, with no claim of mass conservation. Keep these alternative samples separate from production projection and render kernels. Use checked optional C++ numerical kernels and retain a Python path.

## 中文摘要

保留原有物理时间调度和相机路径存储。按目标身份、时间和位置建立跟拍轨迹，明确处理缺失区间。广角相机提供射线、立体角和像素有效性。对探测器分片，保留完整气体几何，恒星先全局投影。单写入器按完成位图续写 HDF5，核验数据源与观测配置。边界和重建剖面用于独立诊断，反距离加权点采样不保证质量守恒。
