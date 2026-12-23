# 可视化维护指南

[English](AGENTS.md) · [用法](README.zh-CN.md) · [上级指南](../AGENTS.zh-CN.md)

先读 [ADR-045](../../docs/adr/0045-visualization-and-field-storage.md)。
本包负责适配，计算保留在原所属包。区分立即求值和绑定配方，显式保留物理几何。
遵循 [ADR-056](../../docs/adr/0056-simulation-imaging-and-figures.zh-CN.md)。
导入及标量测量期间不加载 SQL、`plot` 和 Matplotlib。将实测图像交给[面板布局](../plot/panels/layout.py)，
保留本层的观测配准与分片偏移。签名编码过程中不能写文件。
用[场景](../../tests/test_viz_scenes.py)、[观测](../../tests/test_viz_observations.py)和[存储](../../tests/test_viz_storage.py)测试原生及回退路径。
