# ADR-028 · Explicit particle reuse for serial database workloads

2026-12-12 · The user chose an optional `with db.particle_cache()` across batches, with release at exit and unchanged default loading. Implementation merged in [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61).

1. Keep the existing execution coordinator and result policies. Only requests for particles from registered database handles can touch the cache. Recheck the registered root, location and loader binding on each request. Keep one entry per scope keyed by typed root identity, location ID and URI, and loader instance. Evict before a replacement load. Reject incorrect root counts and discard failed loads.
2. Retain the untransformed root privately. Make a pynbody copy-on-access root before unit conversion and exact selection. Preserve filename and partial status for ordinary loads. Frame replay keeps its independent synthetic identity. [ADR-016](0016-replayable-particle-selections.md) still governs order and duplicates. Use one implementation to materialize decoded indices in the ORM and Database.
3. Release cache references on clear, scope exit or database close. Nested serial scopes are independent. No file polling, cross-worker sharing, new cache addresses, SQL schema changes or extra scientific result versions. Caller-held views can outlive the scope. Each accessed field can require a full root-sized copy.
4. Validate the exact Selection block that supplied the indices. Retain descriptor lookup for historic inline indices. Let Run completion check its own pinned version once. Standalone saves still verify the receipt directly. Preflight and current result checks stay separate to handle concurrent refresh.

## 中文摘要

用户选择显式使用 `with db.particle_cache()` 跨批次复用，原有加载方式不变。每个串行作用域只保留一个原始快照，每次重查根身份、位置和加载器绑定。退出或清空时释放缓存引用。计算前按需隔离根字段，再转换单位并选取精确粒子。普通读取保留文件身份，坐标重放沿用独立身份。单个字段可能需要复制整个根数组，仍在使用的视图可以延长快照寿命。

新记录直接验证所引用的粒子块，旧记录保留内联索引回读。两条路径共用粒子族顺序和重复索引规则。关联 Run 的固定版本由完成流程核验，手动保存仍直接核验。保留预检之后的当前版本复核，以识别并发刷新。
