# ADR-025 · Readable calculator keys and saved bin measurements

2026-12-12 · User choices confirmed. Implementation merged in [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61).

The user chose a self-contained key for ordinary recipes, the existing full
hash for cache identity and a snapshot of every materialized bin quantity at
save time. No database lookup may be needed to interpret a key.

1. A readable key is a versioned spelling of CalculatorSignature. Only the
   existing node encoder and decoder determine scientific identity. Apply the
   same registered-type, version and reconstruction checks as portable jobs.
   Keys never evaluate Python text. Load trusted project classes first.
2. Ordered eager queries are scientific inputs under ADR-022. They run in
   the measured frame. A lazy query observes the particles at query time.
   Existing keys cannot reveal eager queries missing from old signatures.
3. ValueCodec saves a bin grid once with the quantities already materialized
   on it. Reading needs no snapshot, particle indices or executable payload.
   Use the existing BinAxis, BinsArray and plotting code. An absent quantity
   is unavailable. An explicit new save captures later queries in a new
   version. Pinned historical results never gain fields from later saves.
4. Use lossless compression only when it reduces the stored bytes. Preserve
   the old array reader and the full result address. No schema migration of
   registered objects or automatic combination of different versions.
5. Project the field inventory into the existing per-version ResultSummary.
   A full debug record points named outputs at their root grid when shared.
   Use the selection path and full filter hash for subset reuse. Display
   labels never decide whether two selections match.

用户已确认普通计算器使用自包含的可读键，缓存沿用完整哈希。签名通过原有注册类型和
版本检查重建。预计算项属于测量定义。保存时在同一网格下记录当时已有的分箱量，读取
不加载粒子。新增查询后再次保存会产生独立版本。旧签名缺失的预计算项无法反推。
字段清单复用按版本保存的 ResultSummary。完整调试记录通过具名引用复用主网格。
子选择缓存使用父路径和完整过滤器哈希，展示名仅供阅读。

[Keys](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0024/en.md) · [Bin values](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0025/en.md)
