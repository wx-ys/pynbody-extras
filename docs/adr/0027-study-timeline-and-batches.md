# ADR-027 · Study timelines and catalogue batches

2026-12-12 · User approved the existing Study and StudyTable with an optional timeline, retaining gaps. Implementation merged in [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61).

1. Follow FirstProgenitorID from the requested coordinate or the explicitly imported subtree root. Retain recorded nodes only. Keep three distinct gaps for an unbound catalogue, an absent subhalo and unknown particle membership.
2. Only registered exact inputs enter the Study grid. Gaps are annotations and never get fabricated inputs, runs, values or cache addresses. Use the existing coordinator, typed identity and calculator signature. A readable key is another spelling of that signature.
3. Include the immutable project, tree name, revision, ordered coordinates and gap reasons in a v2 Study definition. Its digest pins the axis. Keep ordinary v1 definitions and their digests unchanged. Both use the existing portable StudyTable envelope. A timeline view aligns values using the table's own scalar conversion, masks and receipts. A filtered table still shows the original axis with excluded rows masked.
4. One catalogue page produces one independent Study. Use keyset pagination with stable primary keys. A stream is consumed on demand. Batch boundaries do not imply a global read snapshot or global uniqueness. Preflight checks share immutable metadata within one operation. Mutable particle snapshots are never shared between calculations.

用户确认沿用 Study 和 StudyTable，保留主分支上每个实际节点，并在可选时间轴中记录缺失原因。
普通研究沿用 v1 定义与摘要。带时间轴的研究使用 v2 定义，保存项目、树名、版本、坐标与缺口。
只有已知精确成员的对象参与执行。时间轴使用原表的单位转换和结果引用，被筛掉的行仍以掩码表示。
大目录按主键分页，每批独立冻结。跨批次不承诺全局一致读或去重。预检仅复用元数据，不共享可变粒子快照。
