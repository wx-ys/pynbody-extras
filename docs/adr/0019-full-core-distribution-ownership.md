# ADR-019: Full and lightweight distribution ownership

Date: 2026-11-09
Status: superseded by [ADR-105](0105-single-distribution.md). The original proposal and names were approved.
Work items: SPIKE-0001, TASK-0002

## Decision

Use `pynbodyext-core` to own every `pynbodyext/**` Python/native/CSS path.
Use `pynbodyext` as a metadata-only full distribution requiring exactly the same
core version plus SQLAlchemy >=2.0. Keep Python >=3.11 and pynbody >=2.8.0.
Core retains optional store/image/dev/bench extras; full forwards those extras
to the exact core version. No two distributions own the same installed path.
Use one version source and synchronize pyproject/uv.lock with both members.

The user reviewed docs/design/packaging-decision.md and answered
“批准该发行方案与候选名称”. Names are approved candidates, not reserved or published.

## Consequences

Preserves ADR-005: the default full installation includes ORM; a documented core
installation supports calculations without SQLAlchemy. Extras add dependencies;
--no-deps is not a supported lightweight path. Validate actual wheel and sdist
installations outside the source tree. Include all C++ headers and assert actual
native presence/import because optional compilation may exit 0 after failure.
Test install/uninstall ownership and old single-distribution upgrade behavior.
Record each supported platform cell passed/failed/not-run with evidence.

No registry publication or untested cross-platform certification. See the
[approved proposal and experiment evidence](../design/packaging-decision.md).
