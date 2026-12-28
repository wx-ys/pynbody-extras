# TASK-0017 · Scientific contracts across pynbodyext

> **Historical trial.** [ADR-069](../../adr/0069-flat-disclosure.md) replaced the action and domain routes described in this series with a flat catalogue. See the [current reader guide](../../agent/disclosure.md).

[简体中文](zh-CN.md) · [Disclosure](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0074/en.md) · [Conventions](../../agent/docstrings.md)

## Goal

Apply the stellar-bar approach across the installed analysis catalogue in batches. Readers should find inputs, definitions, limits, compatible operations and tested examples without reading implementation files. Keep the five existing actions and their order.

## Acceptance criteria

- [x] Link all seven subjects and their measurement families to scientific contracts and examples. Preserve the bar input matrix.
- [x] Extend role-appropriate documentation across the package. Close the 39 missing exported docstrings, distinguish measurements from helpers and report remaining gaps.
- [x] Make support workflows discoverable for input preparation, calculation, observation, persistence and replay. Keep formulae with their scientific owners.
- [x] Execute examples with explicit inputs, check numerical meaning and validate installed disclosure, signatures and indexed content. Keep scientific behavior unchanged.

## Batches and verification

Start with particle and gas calculations, catalogues and histories, projected and spatial measurements. Cover computation and support interfaces in parallel. Check the regenerated inventory and resource, run relevant examples, package checks and full tests. Only commit locally.

## Outcome

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 (`36f0446`). [Verification](handoff.md)

The [installed guide](../../agent/disclosure.md) now documents seven topic
workflows and 68 measurement families. Each family points to one representative
API. Read the [worked combinations](../../agent/workflows.md) or inspect the
[coverage report](../../agent/audit.md). All 675 exported classes and routines
have their own summaries and Examples sections, including the 225 names in the
properties index. All five action choices keep the same order. Only the stellar-bar
pilot has a goal-by-input matrix. Members and unlisted definitions retain separate
coverage counts.

See [handoff](handoff.md).
