# ADR-051 · Observation diagnostics and input selection

Original proposal / 原提案 · [FEAT-0062](../work/FEAT-0062/en.md) · Implementation merged / 实现已合并 · [PR #104](https://github.com/wx-ys/pynbody-extras/pull/104)

Extend the existing versioned View with additive scalar modes. Leave historical requests, output names and fingerprints unchanged. For each batch, combine positive finite path weights with finite samples. Compute dispersion using centered values. Peak depth is the midpoint of the first maximal constant segment measured from the camera near plane. Refuse unsupported statistics on reconstructed fields. An exact scalar projection must be independent of the render.

Keep physical camera and plotting adapters in viz. Measured LeafGrid results retain their existing tree geometry and produce ordered crossings through the same traversal as leaf_ray. Share the projection reducer and emission integrator. The adapter is eager. Neither plot nor calculate imports properties. Only explicit plotting creates artists. Display state and event callbacks stay outside the calculator signature. Transfer diagnostics fix other fields explicitly and distinguish grey gas absorption from the foreground stellar dust model.

A detector window stores its global pixel offsets and camera alongside physical edges. Read only selected outputs and explicitly decimate for preview. A subwindow is not an Observation with a changed camera. Preserve full reads and file integrity checks.

Inspect and read AREPO snapshots as an opt-in scientific input adapter. Keep raw dataset conventions outside the generic HDF5 reader and calculator execution. Use explicit cosmological scaling and particle-center selection. Do not infer a halo ID, silently cut Voronoi generators, or change Study planning. Keep yt out of the runtime dependency graph.

## 中文摘要

在保留旧请求与签名的前提下扩充 View 的标量统计。弥散用中心化数据，峰深为从近端到首个最高常值段中点的距离。明确拒绝无法保证准确的重建组合。实测叶网格复用穿胞、投影和辐射积分。显示状态独立于配方。传递函数诊断显式固定其余字段。分片窗口保留原相机及像素偏移，抽样预览独立于全分辨率测量。AREPO 读取按粒子中心筛选，不推断目标身份或裁剪 Voronoi 几何。无需安装 yt。
