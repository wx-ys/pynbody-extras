# FEAT-0025 · 在共享网格上保存已计算的分箱量

[ADR-0025](../../adr/0025-readable-keys-and-bin-values.md)

## 复现

可移植编码器对 BinNDResult 抛出 ValueError。实时网格复制到 Study 单元格时递归访问了所属对象。

## 方案

仅保存当前已计算的量。不同字段、粒子选择和 SPH 图共用坐标，保留单位、数据类型和几何，并为每个版本登记字段清单。缺失字段直接报错，不加载粒子。

## 验收标准

- [x] 空版本、仅质量版本、增加密度后的版本保持独立。矩形图可以切换两种色图。SQLite 文本往返保留记录。另有测试覆盖 SQLAlchemy 关闭后重开和命中缓存。

## 验证

`python -m pytest -m "not data and not slow" tests/test_saved_bins.py tests/test_value_codec.py tests/test_result_store.py tests/test_database.py`

[交接与验证](handoff.md)

## 结果

各版本分别保留了字段清单。2 × 3 网格可用 `magma` 和 `viridis` 重绘。重开 SQLite 后命中缓存无需加载粒子。

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [三平台验证](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
