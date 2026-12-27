# TASK-0016 · Audit public APIs and pilot progressive disclosure for stellar bars

> **Historical trial.** [ADR-069](../../adr/0069-flat-disclosure.md) replaced the action and domain routes described in this series with a flat catalogue. See the [current reader guide](../../agent/disclosure.md).

[简体中文](zh-CN.md) · [Evidence](handoff.md)

## Scope

An analysis agent needs to find a scientific operation, check its inputs and reuse existing calculations.
The package guides map responsibilities but an export can be a result, a configuration,
a function, or a node. A query may also exist only through a registry.

## Acceptance criteria

- [x] Produce a reproducible package-wide inventory with export paths, aliasing and collisions, source locations, roles, public members, documentation gaps and built-in query operations. State scope and limitations.
- [x] Specify NumPy-style docstrings by role and the source of truth for each discovery layer. Keep task navigation independent of Python imports, recipe identity and execution.
- [x] Pilot stellar bars with bilingual decision guidance, machine-readable routing, selective retrieval, checked docstrings and a reproducible example. Distinguish geometry, available columns, particle access, frames, estimators and uncertainty.
- [x] Exercise positive, ambiguous and unavailable cases, archived data, composition and non-detections. Preserve public behavior, imports, numerical algorithms, dependency boundaries and stored recipes.

## Verification

Run failing contract tests first, then check reproducibility, signature and example tests,
guide links, the standard Makefile checks and the full suite. Use synthetic stars for the pilot.
A production discovery API, an MCP service, package-wide docstring migration and model benchmarking
are separate work. See [TASK-0012](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0012/en.md) and [TASK-0015](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0015/en.md).

## Outcome

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 (`36f0446`). [Verification](handoff.md)

See the [audit](../../agent/audit.md), [role-specific contract](../../agent/docstrings.md),
[ADR-059](../../adr/0059-progressive-disclosure.md) and [stellar-bar workflow](../../agent/bars.md).
Use the [selector](https://github.com/wx-ys/pynbody-extras/blob/36f0446e555ac1fa7acdba14e773c1b0fcfb3285/scripts/bar_discovery.py) with a source and goal or read a single
pilot entry by name. The new documentation covers ten entries. The five edited library
files have identical syntax trees to 08388d3 after removing docstrings.

See the [handoff](handoff.md) for test evidence and limits.
