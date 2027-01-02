# ADR-027 · Study timelines and catalogue batches

2026-12-12 · User approved the existing Study and StudyTable with an optional timeline, retaining gaps. Implementation merged in [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61).

1. Follow FirstProgenitorID from the requested coordinate or the explicitly imported subtree root. Retain recorded nodes only. Keep three distinct gaps for an unbound catalogue, an absent subhalo and unknown particle membership.
2. Only registered exact inputs enter the Study grid. Gaps are annotations and never get fabricated inputs, runs, values or cache addresses. Use the existing coordinator, typed identity and calculator signature. A readable key is another spelling of that signature.
3. Include the immutable project, tree name, revision, ordered coordinates and gap reasons in a v2 Study definition. Its digest pins the axis. Keep ordinary v1 definitions and their digests unchanged. Both use the existing portable StudyTable envelope. A timeline view aligns values using the table's own scalar conversion, masks and receipts. A filtered table still shows the original axis with excluded rows masked.
4. One catalogue page produces one independent Study. Use keyset pagination with stable primary keys. A stream is consumed on demand. Batch boundaries do not imply a global read snapshot or global uniqueness. Preflight checks share immutable metadata within one operation. Mutable particle snapshots are never shared between calculations.
