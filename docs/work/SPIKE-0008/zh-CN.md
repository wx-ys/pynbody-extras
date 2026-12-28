# SPIKE-0008 · 提议保持顺序的 SPH 行块索引与原生融合归约

[English](en.md) · [议题 #127](https://github.com/wx-ys/pynbody-extras/issues/127) · [ADR-058](../../adr/0058-centre-sampled-sph.zh-CN.md) · [验证记录](handoff.md)

## 范围

评审 `SphRender` 在 `sampling="center"` 下的两项改动。P4 为每个行块筛选核支撑范围可达的粒子。
P5 在原生循环内直接累积部分统计量。本次交付供人工评审的设计草案。
库、示例、公开采样选项和原生绑定均保持原样。

## 验收标准

- [x] 区分构造配对与归约完整图像的实测成本，说明本地证据的局限。
- [x] 定义 P4 的支撑范围判断、保序遍历、内存边界、裁剪和所有权规则。
- [x] 说明哪些归约可先进入 P5，哪些需要进一步数值验证，哪些保留通用路径。
- [x] 分别列出两个阶段的验证方法、回退条件和待评审问题。

## 验证

检查双语草案、本地链接、工作项元数据与索引。草案中的数值和性能验收留给后续实施评审。
两个阶段都要遵守已有的[加权查询](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0065/zh-CN.md)和[极端核支撑](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/BUG-0023/zh-CN.md)约定。

## 结果

[PR #128](https://github.com/wx-ys/pynbody-extras/pull/128) 记录了已批准的 [ADR-058](../../adr/0058-centre-sampled-sph.zh-CN.md)。[议题 #130](https://github.com/wx-ys/pynbody-extras/issues/130) 跟踪两个阶段的实施与验证。
