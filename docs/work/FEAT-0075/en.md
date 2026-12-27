# FEAT-0075 · Measurement choices by goal and available data

> **Historical trial.** [ADR-069](../../adr/0069-flat-disclosure.md) replaced the action and domain routes described in this series with a flat catalogue. See the [current reader guide](../../agent/disclosure.md).

[简体中文](zh-CN.md) · [Scientific contracts](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0017/en.md) · [Reader decision](../../adr/0060-packaged-disclosure.md)

## Goal

Let an external agent compare the available paths to a scientific goal, including cases where a stored product suffices or particle data are essential. Keep the existing read-only core entry point, five actions, API references and stellar-bar pilot.

## Acceptance criteria

- [x] Cover all 68 families under the seven subjects with reviewed bilingual goals, available inputs, requirements, scientific limits and links to reusable operations.
- [x] Disclose one choice at a time. Distinguish unreported information, failed preconditions, missing inputs and unlisted combinations. Keep ambiguous goals open.
- [x] Separate a direct measurement from an explicit composition. Explain how to investigate a genuine capability gap without treating missing data as a reason to implement an estimator.
- [x] Validate every link, the original bar matrix, pagination, language fallback and the installed package without reading snapshots, imports of scientific modules or external services.

## Test plan

Check direct and composed cases with synthetic inputs, omitted and contradictory declarations, every matrix cell, regeneration, release artifacts, type checks and regression tests. Keep changes and commits local.

## Outcome

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 (`36f0446`). [Verification](handoff.md)

The [installed matrices](https://github.com/wx-ys/pynbody-extras/blob/36f0446e555ac1fa7acdba14e773c1b0fcfb3285/docs/agent/matrices.md) contain 175 goals and 303 input
paths across 68 families. The 242 direct paths and 61 compositions reuse
the audited operations. All ten pilot routes retain their original paths.
See [handoff](handoff.md) for evidence and limitations.
