# BUG-0019 · 核对 FamilyFilter 筛选后的气体字段与原生气体视图

[English](en.md) · [FEAT-0029](../FEAT-0029/zh-CN.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 复现

使用 `tests/test_particle_cache_gadget.py` 的 `write_gadget` 样本，转为物理单位。每次重新加载，比较 `obj.load().gas["rho"].sum()` 与 `ParamSum("rho").filter(FamilyFilter("gas"))`。9 粒子样本中，后者尝试 SPH 平滑并报错。换成 `u` 会抛出 `KeyError`，而 `mass` 一致。开关粒子缓存均可复现。

要复现无报错的偏差，只把头部两处计数和数据集中的暗物质粒子数改为 128，位置取 `np.random.default_rng(4).uniform(0, 20, (128, 3))`，质量均为 1，速度为 0，编号 101–228，保持单位。相同 4 颗气体粒子在两条路径下分别得到约 7.8402 × 10¹⁰ 和 2.4822 × 10⁹ Msol kpc⁻³。求和仅用于核对读取的字段，不能当作密度积分。

## 验收与验证

- [x] 先写能复现偏差的测试。比较两种样本在开关 `db.particle_cache()` 时的字段值、单位和根索引，覆盖嵌套选择和字段缺失。
- [x] 确认粒子族原始字段与推导值的优先级、旧结果地址如何处理。变更 Calculator DAG 或身份前记录决策。
- [x] 在新库对照 `manual` 和 `auto → auto → refresh`，重开后保留固定版本。在新加载的视图上核对原生族字段。
- [x] 防止在已存字段和推导量之间静默切换。在开启和关闭粒子缓存时验证字段冲突报错，且结果不入库。

## 结果

[ADR-030](../../adr/0030-filter-family-views.md) 记录了用户确认的原生族视图和签名版本 1。保留公开布尔掩码、原始顺序和重复成员。旧回执仍可读取，新签名防止自动命中旧测量。读取同时存在于全局和当前族的同名数组会触发 `ValueError`。失败结果不入库，根数组保持不变，无关字段仍能读取。请使用独立的工作视图分别计算全体和气体密度。

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) 已合并。粒子族视图、同名字段冲突和缓存测试通过。 [验证记录](handoff.md)
