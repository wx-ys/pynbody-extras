# ADR-044 · Compose volume measurements and named image channels

Original proposal / 原提案 · 2026-12-22 · [FEAT-0055](../work/FEAT-0055/en.md) · Implementation merged / 实现已合并 · [PR #97](https://github.com/wx-ys/pynbody-extras/pull/97)

## Context

A grid can carry multiple fields in arbitrary axis order. Voronoi data has different geometry, while both sources can supply physical images for the existing image operations. Display RGB has already discarded information needed for photometry.

## Decision

Use the existing Post registry and Calculator signatures for volume transforms and image-producing operations. Preserve axis names, physical widths, units and missing samples. Use explicitly supplied physical periods for gas geometry. Store detached sites and scalar fields as a Measurement, rebuilding spatial indexes only when needed. Keep camera parameters portable. Leave rendering in plot and expose linear channels through ImageData. Reuse existing image operations per channel. Restrict the optional C++ extension to numeric arrays with reference paths and keep all unit and recipe handling in Python.

## Consequences

The portable `multiband_v1` record holds ordered name and image pairs.
Each image keeps its existing `image_v1` representation. Rebuilding the
mapping validates alignment and rejects duplicate names. Sorting the keys
would silently change the default RGB assignment.

Narrow the public type of FieldJob.volume from BoundPost[VolumeData] to its subtype VolumePlan to expose the new operations. Keep the original value.as_volume binding registered for replay with its original signature and hash. New chains have a dedicated plan identity, so caches may need refilling.

Grid smoothing assumes a regular grid and normalizes finite support while preserving missing cells. Gradients use physical cell centres. Saving a gas measurement costs space proportional to the selected sites and fields. Colour indices require compatible calibration. RGB display is terminal.

## 中文摘要

复用 Post、Calculator 签名和 ImageData，按物理轴处理体网格。气体测量保存脱离快照的生成点、具名标量场与显式周期，索引按需重建。线性通道可做科学测量，最终显示再转换为 RGB。C++ 只处理数值数组，保留 Python 参考路径。规则网格平滑保留缺测单元，颜色指数要求标定可比。
多波段存储以有序的名称与图像对保留默认 RGB 顺序。历史体配方仍可重放，新建的 VolumePlan 使用独立签名键。
