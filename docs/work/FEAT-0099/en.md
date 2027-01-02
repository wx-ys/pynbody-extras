# FEAT-0099 · Scientific inputs, snapshot selection and orbit execution evidence

[Decision](../../adr/0108-scientific-inputs-and-execution.md) · [Handoff](handoff.md)

## Goal

Keep the intended physical quantity, the actual particle space and the evaluator that produced a result unambiguous. This implements the first group of the reviewed input, execution and adapter design. Change the public API before release. Preserve original stored results.

## Reproduction on f7312798

- For a unit triangle with normal speed 2 kpc/Gyr and density 3 Msol/kpc³, supplying the wrong density key or a successful null produces 2 kpc³/Gyr. Both reach a saved Study, a cache hit after reopening SQLite and an offline table as successes.
- Read rows [0, 1] then [2, 3] of a four-particle snapshot with masses 1 through 4 Msol and a shared named loader. The second run reuses 3 instead of measuring 7.
- Compile a spherical isochrone in NumPy, then request native or an unknown backend in build_library. The library records either name despite using the same analytic evaluator.

## Acceptance criteria

- Separate mass and volume operations. Validate exact roles before evaluation, reject unavailable values before integration, preserve zero and isolate runtime failures from independent outputs. Test scientific units, recipe replay, persistence and offline reading.
- Give logical identity a single decoder. Check malformed declarations and typed components. Distinguish partial roots, their views and full inputs in either order. Check loading and isolated copies against registered evidence. Keep uncertain selections transient.
- Verify explicit AREPO particle and field semantics against live and chunked reads, including material particles versus tracers and supplied versus derived values.
- Resolve the actual orbit evaluator once. Reject conflicts before integration. Preserve effective implementations and the requested policy separately. Keep numerical guarantees distinct from pure resource settings.
- Use focused counterexamples, cross-layer tests, static checks and full project checks. Document limits and retain failed experiments in the handoff.

## Boundaries

The full Post migration, product codecs, study scheduling and resource coordination are separate work. No stored evidence is rewritten. The caller remains responsible for source revisions, loader semantics and stable borrowed arrays.

## 中文说明

本批分别声明质量与体积通量，统一逻辑快照身份的基础解析，记录部分读取范围并核对重载，验证模拟样本与字段含义，区分轨道计算请求和真实实现。以零密度、无效输入、交换选区顺序、重开数据库和已编译势场为验收对照。允许变更未发布接口，保留历史结果。
