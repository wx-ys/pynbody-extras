# ADR-017: Versioned root-input job manifests

Date: 2026-11-09
Status: accepted — user explicitly approved FEAT-0005–0012 contracts on 2026-11-09
Work item: FEAT-0011

## Context and approval

The user reviewed docs/design/implementation-approval.md and answered
“批准全部 FEAT-0005–0012 合同”. This records that specific approval before
implementation. The existing Calculator DAG, ResultStore and ORM remain the
owning seams. Verified local predecessors may be used sequentially without
claiming remote merge. Existing user changes are preserved.

## Decision

Implement design §7 using frozen JobSpec with schema, calculator_signature_text, input_id, location_id, store_name and reuse. Public APIs: JobSpec.from_calculator(...), to_json(), from_json(), execute(repo). Strict built-in field types; positive integer IDs, no bool IDs, nonempty store_name. Only default RunOptions. Refuse unstable or nonconstructible signatures, unknown fields/schema; rebuild only already available registered calculator types. execute calls repo.run_input; bindings supplied at execution, never serialized. Root inputs only; selection jobs are a later separate schema. Do not expose _EvaluationPlan or call this a new execution engine.


## Consequences and boundaries

Follow the [contract](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0011/en.md) and its acceptance matrix.
No additional executor, implicit binding, automatic history GC, legacy database
migration or external publication is authorized by this decision. API failure
semantics, typed identity and pinned references remain explicit. SQLite/Linux
verification does not certify other platforms or SQL dialects. Each increment
must record failing and passing tests, a handoff and the review status.
