# ADR-031 · Replay and display boundaries / 回放与展示边界

2026-12-13 · Implementation merged / 实现已合并 · [PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) · TASK-0007 · [Evidence / 验证](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0007/handoff.md)

## Decisions within existing contracts

| Operation | Decision and alternatives | What breaks without the shared rule |
| --- | --- | --- |
| Read or resume a saved result | Use ADR-006 typed keys for replay, loaded views and discovery. A Database halo number is the one place where a float can appear. For zero, `SaveOperation.receipt_texts` also tries the other sign after verifying RecordRef equality. Keep the persisted JSON intact. | Python equality conflates 1, True and 1.0. JSON alone separates signed zeros and can expose a pending result. A migration would impose an unnecessary rewrite. |
| Observe publication | `SaveOperation.pending_receipt` describes unfinished producer writes. Recovery still finds the exact version, even through an equivalent spelling. Preserve the separate lookup of completed writes for idempotent recovery. | Hiding every incomplete operation would hide an already confirmed version during reuse. |
| Size a SQLite operation | `key_batches` reads the active driver's limit, reserves fixed parameters and accounts for composite key width. Use the existing connection and transaction. Grouped children with multiple parents filter an ordered source query against an in-memory set, including unpinned children exactly once. | A fixed batch of 500 can overflow. Splitting transactions can mix pre-refresh and post-refresh pointers. The parent set can read more sibling metadata when a locator is heavily shared. |
| Compare coordinate frames | Cache only the verdict for the exact stored context string inside one receipt and query. Keep no particle arrays or decoded selections. | Repeated output paths would decode the same target multiple times. A longer lifetime could mask changed metadata. |
| Prepare calculator parameters | Keep `RuntimeCalculatorBase.execute` and its existing hooks. Remove three private `_resolve_params_runtime` methods whose callers disappeared in `2fa7cb7`. | The old path bypasses prepared runtime hooks. Reusing it for transforms would risk measuring on the target instead of the filtered view. |
| Render built-in cards | Share ordered block dispatch and iteration locally. Each style owns markup, escaping and the decision to expand a report. | Exact-type lookup misses subclasses. A shared HTML template would mix restricted and rich rendering policies. |
| Choose image scales | Measure only missing bounds. Use the same scale for the image and its bar. Named norms are fresh per layer per draw. Keep the caller's explicit norm instance and existing contour policy. | A second unfitted norm labels the wrong range. Caching by style would carry bounds across maps. |
| Orient a pixel mask | Use `aligned_mask` at the image-method boundary, delegating to `aligned_values`. Preserve fractional weights and the original object in the operation log. | Shape inference fails on square bins. Raw arrays remain image-oriented. Array-level PSF and compositing kernels retain their array contracts. |
| Publish work records | Share ID and type validation across active and archived records. Publish the open queue before writing history. Replace the index atomically, retry once on change and recheck the source metadata. A completed record already has no row. | Missing metadata could silently release a number. An early snapshot could overwrite a newer queue. Keep one writer per task and ledger pair. Cross-worktree allocation still requires coordination. |
| Enforce import constraints | Record directed imports within cycles. Use the same AST scan to limit optional imports on a fully installed checkout. | Membership alone misses a new dependency inside a component. Installed extras can conceal eager imports. |

## Compatibility and review / 兼容性与评审

A result confirmed under an old receipt retains the same payload and address. A corrupted identity now fails before a result reference is exposed. Existing data, calculator signatures, version pointers, native routines and public imports retain their formats and semantics.

For plots produced by earlier versions, check figures that supplied a one-sided named log scale, used a named composite color bar, or passed a typed binned mask to the generic deconvolution or compositing methods. Correcting a misplaced mask can change pixels. There is no change to either numerical deconvolution algorithm.

历史回执和已存载荷原样保留。损坏的身份会在返回引用前报错。单侧对数色限、拼图色条以及直接接收分箱掩码的反卷积与拼图入口按既有契约修正。旧图若使用了这些路径，应复核像素方向和色条。两种反卷积算法本身未变。

[ADR-032](0032-flat-packages-and-sql-backends.md) subsequently moved the execution entry point as proposed in SPIKE-0004. Sharing the identity decoder still needs a separate decision in [SPIKE-0005](../work/INDEX.md).

后续 [ADR-032](0032-flat-packages-and-sql-backends.md) 已按[运行时循环拆分方案](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0004/zh-CN.md)移动执行入口。[逻辑身份解析](../work/INDEX.md)仍需单独决策。
