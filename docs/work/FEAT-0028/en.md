# FEAT-0028 · Measure SubLink main branches and catalogue batches with Study

[中文](zh-CN.md) · [Study](../FEAT-0018/en.md) · [SubLink](../FEAT-0027/en.md)

## Goal

Measure the same quantities at earlier snapshots or across a large catalogue without losing the sample denominator. Keep the original Study coordinator, cache addresses, units and pinned results.

## Acceptance criteria

- Accept registered calculators, full signatures and standalone readable keys. Inspect cached measurements without running a constructor or loading a snapshot.
- Follow actual FirstProgenitorID links. Retain every recorded node, even without a bound catalogue, a registered subhalo or known membership. Distinguish these three cases from missing measurements and real zeros.
- Resolve the usable subset as ordinary Study inputs. Reuse pinned cache hits and compute only the remaining eligible cells.
- Bound catalogue scans and iterator consumption by the requested batch size. Preserve caller order and the existing exact input rules per batch. Freeze the calculation columns when iteration starts.
- Avoid resolving an exact input twice per preflight. Check recipe and root metadata once per distinct column and needed root while retaining execution-time validation.

## Limits

No invented adjacent snapshots, redshifts, elapsed times or particle selections. No shared mutable live snapshots, distributed worker or global transaction across batches.

## Outcome

[ADR-027](../../adr/0027-study-timeline-and-batches.md) records the optional timeline chosen by the user. The new [worked example](../../branch_quickstart.py) exercises both branch and catalogue queries. [Verification and remaining checks](handoff.md).
