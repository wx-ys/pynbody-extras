# SPIKE-0008 · Propose stable SPH slab indexing and fused native reductions

[简体中文](zh-CN.md) · [Issue #127](https://github.com/wx-ys/pynbody-extras/issues/127) · [ADR-058](../../adr/0058-centre-sampled-sph.md) · [Evidence](handoff.md)

## Scope

Review two changes to `SphRender` with `sampling="center"`. P4 would
restrict each slab to particles whose kernels can reach it. P5 would
accumulate selected statistics directly in the native loop. The deliverable
is a design for human review. It leaves the library, examples, public
sampling choices and native bindings unchanged.

## Acceptance criteria

- [x] Separate the measured cost of constructing pairs from the cost of reducing complete maps. State the limits of the local evidence.
- [x] Define the support test, stable traversal, memory bound, clipping and ownership rules for P4.
- [x] Specify which reductions can enter P5, which require further numerical evidence and which retain the general path.
- [x] Define independent checks, fallback conditions and approval questions for both phases.

## Verification

Check the paired proposal, local links, work item metadata and index.
The numerical and performance checks in the proposal belong to future
implementation reviews. Existing [weighted queries](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0065/en.md)
and [extreme support](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/BUG-0023/en.md) constrain both phases.

## Outcome

[PR #128](https://github.com/wx-ys/pynbody-extras/pull/128) records the approved [ADR-058](../../adr/0058-centre-sampled-sph.md). [Issue #130](https://github.com/wx-ys/pynbody-extras/issues/130) tracks implementation and evidence for each phase.
