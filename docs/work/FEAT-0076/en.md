# FEAT-0076 · English L0 to L5 discovery and compact API listings

[简体中文](zh-CN.md) · [Previous evaluation](../TASK-0018/en.md) · [Reader decision](../../adr/0060-packaged-disclosure.md)

## Requirement and compatibility

Give an external reader only the information needed at its current stage, through the existing read-only entry point. This explicit request supersedes the bilingual runtime and eager overview assumptions of FEAT-0074 and FEAT-0075. Keep bilingual contributor records and repository guides. Change the packaged schema and migrate overview tests to explicit levels. Retain paths, section aliases, pagination, scientific checks and the five actions. No execution, scientific imports, dispatch or changes to measurement results.

## Acceptance criteria

- [ ] Provide L0 names, default L1 one-sentence summaries, L2 contracts, L3 definitions, L4 combinations and examples, L5 implementation and extension guidance. Report unavailable information honestly.
- [ ] List all public classes and functions, filter by scope and role, preserve receiver aliases, support pagination and a compact map.
- [ ] Cover every audited method and property with a source summary. Reject new gaps. Ship an English reader.
- [ ] Test offline installed packages, rerun the English blind comparison and record token counts and correctness. Keep all changes local.

## Verification

Use focused tests, the public API inventory, generated catalogue, packaging and regression suites, and independent trials on paired prompts.
