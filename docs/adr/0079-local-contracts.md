# ADR-079 · Local development and contract ownership

[简体中文](0079-local-contracts.zh-CN.md) · [Architecture](../design/architecture.md)

Proposed for human review. Applies to new work and changes to existing code.

## Decision

Use the [package map](../../pynbodyext/AGENTS.md) to pick a boundary. Query one declaration and its callers with [locate](../agent/locate.md). Inspect the local guide, relevant contract sections and executable tests. Runtime disclosure describes the installed release. In a checkout the source decides ownership and line ranges. Generate inventories at integration time from the same declarations. Keep explicit calculator imports and the existing host registries. A new operation should need neither a dispatch edit in the engine nor a new inventory format.

Treat cross-domain imports as contracts. Guard eager imports, deferred cycles, private imports and export identity in tests. The database coordinates construction of input collections and discovery. Query results and selection origins share one ordered match implementation. Storage consumes captured producer identity and never needs to import a live member to do so.

A detached timeline owns projection by (snapshot, subhalo). Single and batch reads preserve the same gap reasons and pinned observations. Histories own snapshot/time alignment and particle coverage. A repeated query ID does not authorize double counting in a physical budget. Geometric displacement, box validation and unit conversion belong with the numerical inputs. Keep method-specific cadence, censoring, half-box ambiguity and weighting decisions local. No persisted format, recipe version or scientific definition changes. Invalid input must fail before producing a plausible measurement.

## Records and trade-offs

The [work process](../README.md#work-items-and-handoff) owns the seven-day rule. Promote decisions here, behavior into references, reproducible checks into tests or benchmarks and usage into guides. A date never retires unfinished work or scientific evidence. Keep only an identity and revision pointer after expiry. Local reservations coordinate linked worktrees. Independent clones also need comparison with the integration base.

A query only provides evidence. Dynamic dispatch, generated names and external consumers still require contract and integration tests. A smaller reading path never weakens the release checks.

## Existing results

[Atomic masses](../../pynbodyext/kernels/abundance.py) are read-only defaults shared across
element budgets, chemistry and gas calculations. Explicit overrides remain local to a recipe.
Validate strict numeric redshifts separately from physical quantities. Masked wrappers can hide
the units of columns and group edges. Recompute affected stratified samples and conditional
percentiles from the original columns if units differed or masks were lost. Rebuild malformed
trajectories with Boolean masks, real observations and finite positions before relying on
crossings, recycling or budgets. Estimators for valid inputs are unchanged. Never overwrite
historical versions automatically.
