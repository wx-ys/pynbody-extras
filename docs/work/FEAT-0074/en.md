# FEAT-0074 · Disclose packaged scientific documentation by task and action

> **Historical trial.** [ADR-069](../../adr/0069-flat-disclosure.md) replaced the action and domain routes described in this series with a flat catalogue. See the [current reader guide](../../agent/disclosure.md).

[简体中文](zh-CN.md) · [Audit](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0016/en.md)

## Context and goal

An external agent needs scientific definitions, available components and extension contracts without opening a checkout. Supply information through one versioned package function. The caller decides whether an estimator is appropriate and whether to implement or run anything.

## Acceptance criteria

- [x] Offer dedicated measurements, composition, derived fields or postprocessors, particle calculators and native implementation in that order. Require evidence of a performance need for the last step.
- [x] Provide compact navigation, search and independent sections for qualified API names, default registries, guides and examples. Preserve ambiguities, documentation gaps and untranslated text.
- [x] Carry the stellar-bar pilot from task and input type through definition, requirements, calls, checks and worked extensions.
- [x] Work without a checkout, optional scientific imports, snapshot access, external services or dynamic code execution. Detect stale resources and verify distribution contents.

## Design and non-goals

See [ADR-060](../../adr/0060-packaged-disclosure.md). No planner, execution adapter, new kernel or changes to scientific algorithms. The user requests local commits only.

## Test plan

Exercise cold imports, navigation, bounded results, translations, examples, pilot routes, regeneration and packaging. Run repository checks and the full suite.

## Outcome

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 (`36f0446`). [Verification](handoff.md)

[The public reader](../../agent/disclosure.md) ships with core. The five [action examples](../../agent/actions.md) share one tested stellar disc. See [handoff](handoff.md) for local verification.
