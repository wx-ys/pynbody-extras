# ADR-059 · Task navigation and progressive disclosure

[简体中文](0059-progressive-disclosure.zh-CN.md) · [TASK-0016](../work/TASK-0016/en.md) · [Pilot](../agent/README.md)

**Historical pilot, superseded by [ADR-069](0069-flat-disclosure.md).** This record preserves the original
selection rules and levels. The [installed reader](../agent/disclosure.md) now uses a flat
tool catalogue. The pilot selector has been retired.

## Problem

A user with a saved profile and a user with particle data may ask for the same quantity.
The usable entry points and even the measurable estimators can differ. Sending an agent
all public names obscures these constraints. A name can denote two different objects,
and one operation can have several public paths.

## Decision

Maintain a task tree for navigation, typed relationships for selecting compatible
components, and the existing Calculator DAG for execution. Link a capability from multiple
topics with the same identity. Use short, independently readable views of the same facts.
Never infer compatibility from a similar name or a See Also link.

| Layer | Read on demand | Owner |
| --- | --- | --- |
| L0 | Task branches, one link per starting point | [Analysis guide](../agent/README.md) |
| L1 | Subtasks, ambiguous quantities, supported data kinds | [Retired pilot rules, see ADR-069](0069-flat-disclosure.md) |
| L2 | Matching entry, input requirements, disqualifiers and result checks | [Retired selector](0069-flat-disclosure.md), [registries](../agent/registries.json) |
| L3 | Effective parameters, return form, valid calls and small examples | [API docstrings](../agent/docstrings.md), tested snippets |
| L4 | Definition, units, algorithm, approximations, uncertainties, references | Notes and References at the scientific owner |
| L5 | Composition, archived inputs, numerical checks and source | [Guide](../agent/bars.md), [example](../../examples/stellar_bars.py), tests |

Stop when the requested question is answered. A user asking for a formula can go directly
to L4 with a known entry. Always retain decisive scientific caveats in a call decision.
Keep the full CSV and registry JSON outside prompts. A summary budget is a design goal.
Measure input tokens and task accuracy with a fixed model and corpus before claiming savings.

## Pilot schema, version 1

The task file binds a scientific decision to source objects. It is read locally. Treat
a change to an existing key's meaning as a schema revision. The Python package version,
bin definition version and Post version are independent.

| Field in the historical pilot | Invariant |
| --- | --- |
| `schema_version`, `topic`, `also_under`, `keywords` | Integer format version, stable task path and optional alternate paths and search terms. Synonyms never imply estimator equivalence. |
| `goals` | Map of goal to a physical definition. The ambiguous input `speed` produces a choice among rate definitions. |
| `sources` | Map of data kind to supported goals and route IDs. A missing pair cannot reuse another estimator. |
| `routes` | Per route, a qualified entry, guide anchor, checks, calls keyed by supported goal and optional underlying science entry. Method paths identify documentation owners. Use the receiver in the call. |
| `composition`, `products` | Qualified producer to consumer or producer to result type for the illustrated edges. They describe the pilot and do not license arbitrary connections. |

The selector joins these records with declared fields and registry requirements. It emits
`choose`, `blocked`, `verify` or `ready`. Only a ready decision exposes a call. A reference
lookup via `--entry` has no execution status. Example code is for a caller to inspect.
The pilot tests exercised every supported pair against synthetic or detached data, then
removed required fields one at a time.

## Boundaries

- The inventory uses source definitions, qualified public paths and effective signatures.
  A task ID, a Python path, a registered Post operation ID and a persisted calculator
  signature have different lifetimes. Documentation edits never change replay identity.
- Registration and geometry checks cannot establish data availability. An absent
  declaration is unknown. Verify fields, selection, units and frame before evaluation.
  Verify version, pinned reference and saved columns separately before replay.
- Prefer a dedicated estimator when it matches the definition. Compose filters,
  transforms, bin queries, measured-value operations and Pipeline outputs using the
  [existing contracts](../../pynbodyext/calculate/README.md). See the [extension guide](../../pynbodyext/calculate/bins/README.md)
  when a new operation is required. Include the correct dependency edges and public
  input type. Leave evaluation to EvalEngine and storage to the existing store.
- Building the audit is a maintainer operation in a full environment. Browsing the pilot
  uses the Python standard library and checkout files. No import-time registry scanning,
  package dependencies, snapshot IO or database access is added to the library.

## Consequences

Hand-author task-specific decisions and scientific caveats. Regenerate the inventories when
names, roles, signatures, registry metadata or indexed text change. Verify the pilot with
positive, missing-input and ambiguous cases. Review the return contract and units against
numerical tests. A future installed catalog must be versioned with core, support optional
backends and pass cold-import tests before being exposed as a public API.
