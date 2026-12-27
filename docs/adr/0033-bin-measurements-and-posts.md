# ADR-033 · Typed bin measurements and composable postprocessors

Accepted 2026-12-20 following the maintainer's approval of the third
[SPIKE-0006 proposal](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0006/en.md). Implementation and verification
are tracked under FEAT-0044.

One BinND executor owns geometry. Scalar fields preserve the dimension of the grid.
The result and the recipe expose matching query syntax. Recipe projections declare
their fields eagerly, within the measurement frame. Saved values have no particle access.
Explicitly version registered algorithms and configuration. Keep historical signatures
for unchanged built-ins and retain the existing property constructors.

A configured Post binds one calculator to create an ADR-014 node. Direct application
uses the identical value kernel. Place general binding in nodes and specialized adapters
in bins. Plotting stays below calculate. Images start with a selected 2-D field.
One-dimensional operations select a curve or a declared group of columns.
A pure postprocessor never needs a simulation. Dehnen's windowed particle measurement
is an independent property, distinct from peak-ring detection on measured profiles.
Use the specified thin-disc convention for the RW key and test it independently.

## 中文摘要

维护者已批准第三版方案。分箱执行器保持统一，声明式选列在变换恢复前完成。
后处理只接收已测数值，绑定后复用现有单源计算器。二维先选列，一维区分单曲线
和多列剖面。保留已有配方和科学定义，加窗棒速单独测量。

## Extension to the remaining properties

Apply the same criterion to each [public measurement](../../pynbodyext/calculate/bins/MIGRATION.md).
A scalar on a fixed grid can be a versioned column. Share computations within that grid
by kernel, version and immutable settings. Distinct ordered axes can impose stricter
constraints than dimension alone. A parameterized column retains its identity on replay.

`select(*keys)` binds the requested columns while the frame is active. All downstream
columns share a detached geometry with the conversion context. Operations such as aperture
kinematics declare the moments needed to combine distributions. Any change of particle
membership, external field model or measurement weights requires fresh measurements.
Preserve the original entry points for those inputs and for results with additional axes.

在保留属性入口的前提下，逐箱标量按网格、内核、版本和参数共享计算。按顺序验证物理轴。
多列在同一变换作用域内取值，离线处理保留几何和单位换算信息。改变粒子成员、外部场模型
或测量权重时需重新测量。

## Review of image and profile operations

`calculate.ImageClumps` is the registered `ImagePost` for a selected image.
`properties.ImageClumps` keeps the original source and field constructor and delegates
to this operation. The plot layer owns the connected-component algorithm. The
`bar_pattern_speed` module names the windowed measurement, which keeps its public
`DehnenBar` identity. Keep physical scale factors with a detached grid, profile
or image until converting a threshold, width or fit to physical units.

图像分割统一走 `ImagePost`，原属性入口负责选择上游字段。加窗棒速按测量对象命名模块，
保留公开类与配方身份。选列、图像和剖面归档时携带物理换算因子。
