# ADR-030 · Family fields in filtered measurements / 筛选后的粒子族字段

2026-12-13 · Accepted by the maintainer / 用户已确认 · [BUG-0019](../work/BUG-0019/en.md)

A boolean mask records membership but cannot tell pynbody which family's
stored fields to read. For gas, an ordinary indexed view can derive a
different density even when the file supplies one.

- Keep the public mask and existing evaluation order. Carry the resolved family
  with the raw result of a FamilyFilter. Intersections retain an unambiguous
  family constraint. Unions, negations and arbitrary masks imply no family.
- Apply the exact selection to its current parent and expose that family
  through pynbody's native interface. Do this lazily when a consumer requests
  the view. Preserve duplicates, order, selection observations and units.
  Sibling predicates still evaluate on their original input.
- The maintainer also chose to fail on a field name collision. Check the
  requested array at read time on the native family view, including reads
  through its subviews. If the root holds both a global array and a stored
  array for this family under that name, raise ValueError before returning
  a value. This prevents storing the ambiguous result. Unrelated fields
  remain usable. Never delete, reload or replace the caller's root arrays.
  A copy-on-access snapshot can copy only the shadowing value. Also
  check each backing root using array names alone, without forcing a load.
- Bump FamilyFilter to signature version 1. Existing recipes that contain
  it get a different hash. A v0 result remains readable by pinned receipt.
  No rewrite of historical payloads, aliases or Study definitions.

公开返回值仍为布尔掩码。直接使用 FamilyFilter 或通过交集明确限定粒子族时，
下游计算在原始父选择内读取原生族视图。保留顺序、重复成员、单位和观测记录。
并集、取反和普通掩码不推断粒子族。交集的两个条件仍在相同输入上求值。
用户确认同名冲突应报错。读取字段时，如果根快照同时持有该名字的全局数组
与当前族数组，抛出 ValueError，避免错误结果入库。该检查同样适用于下一级
视图，不阻止其他字段的读取，不删除、重载或替换调用者的根数组。
按需复制可能只复制遮挡字段，检查时沿副本回溯到源快照，只核对字段名。
FamilyFilter 的签名版本升为 1，新配方不会命中旧结果，旧回执仍能读取原版本。
旧别名和 Study 定义保持原有绑定。
