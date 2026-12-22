# FEAT-0056 · 统一可视化场景、可重放观测与数据库场存储

[English](en.md)

## 背景与目标

#97 合并后，用户要求实现可视化设计的前三阶段。统一已测量的值、数组、模拟快照、配方与已存产品的入口。保留原有物理定义与无关操作的缓存标识。

## 验收标准

- [x] 第一阶段。提供 pynbodyext.viz、数组几何检查、Bin2D 与 Bin3D 适配、粒子沉积和 Voronoi 场景，复用图像和体后处理。以可选 C++ 加速大数组准备，并保留 Python 参考实现。
- [x] 第二阶段。用固定相机和传递函数组合具名科学图与线性波段。通过 Calculator、Post、ImagePlan 和便携存储重放。保留覆盖率、透射率和单位。
- [x] 第三阶段。无须解码载荷即可浏览场元数据。在 Database 内联值之外，支持版本化外部 HDF5 存储与选区读取。验证丢失或变动的文件以及固定版本读取。
- [x] 保持 SQL 可选，检验签名、导入、原生对照、真实 AREPO 数据、数据库重开、示例与项目检查。

## 非目标

多量共用射线遍历、相机与演化时间调度和高级插值留待后续阶段。不隐式筛选粒子、配准空间、标定或删除文件。

## 设计与验证

见 [ADR-045](../../adr/0045-visualization-and-field-storage.md) 和[交接记录](handoff.md)。先编写失败的测试，再验证单独及组合操作。

## 结果

三个阶段均已在 [pynbodyext.viz](../../../pynbodyext/viz/README.zh-CN.md) 实现。[AGORA 示例](../../../examples/viz_observation.py) 验证了 SQLite 和 HDF5 重开后的结果。两个四线程合成样例的带掩码数组转换加速分别为 2.34 倍和 2.93 倍。[交接记录](handoff.md) 包含测试范围和使用限制。已在 [PR #98](https://github.com/wx-ys/pynbody-extras/pull/98) 合并，提交为 `7ffb1a1`。
