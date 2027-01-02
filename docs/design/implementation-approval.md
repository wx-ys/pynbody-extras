# Implementation contract review · 2026-11-09

The maintainer approved FEAT-0005 through FEAT-0012 and the proposed package names
for local implementation. The [original review](https://github.com/wx-ys/pynbody-extras/blob/d9a824ace1c4143da522652454a3c18f8ed32f3a/docs/design/implementation-approval.md) preserves the
approval wording. See the [integration record](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/design/integration-2026-11-09.md)
for later merges and checks.

At review, BUG-0010 through BUG-0012 had passed locally on `codex/sequential-review-fixes`
from `5df15dd`. The fast suite passed 1,155 tests with one skip and four deselections.
The full suite passed 1,159 with one skip.

| Stage | Approved specification | Decision | Scope and failure handling |
| --- | --- | --- | --- |
| M1 | [FEAT-0005](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0005/en.md) | [ADR-011](../adr/0011-sample-cell-references.md) | Keep pinned SampleRow references in JSON, filtered tables and DataFrame metadata. Reject mismatched rows, hashes or versions. Load without backend reads and leave legacy references empty. |
| M1 | [FEAT-0006](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0006/en.md) | [ADR-012](../adr/0012-run-execution-context.md) | Copy validated tool versions and random seed at invocation time. Retain URI, loader, revision and available versions on failure and cache hits. The snapshot describes the invocation only. |
| M1 | [FEAT-0007](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0007/en.md) | [ADR-013](../adr/0013-local-external-file-references.md) | Encode an immutable local file descriptor without I/O. Only explicit inspection checks availability, size or checksum. Reject relative paths, remote locations and invalid fields. |
| M2 | [FEAT-0008](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0008/en.md) | [ADR-014](../adr/0014-dag-value-postprocessors.md) | Use one upstream Calculator and static options. Delegate evaluation to the existing DAG and pass the measured value to `process`. Reject Result and RecordRef inputs. |
| M2 | [FEAT-0009](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0009/en.md) | [ADR-015](../adr/0015-catalogue-object-metadata.md) | Register catalogue metadata with typed keys. Allow a subhalo host only within the same catalogue. Keep root provenance separate from physical hosts. |
| M2 | [FEAT-0010](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0010/en.md) | [ADR-016](../adr/0016-replayable-particle-selections.md) | Register verified selections on untransformed roots. Preserve root-relative order and duplicates within family blocks. Reject invalid indices, incompatible family order and unstable filters. |
| M3 | [FEAT-0011](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0011/en.md) | [ADR-017](../adr/0017-root-input-job-manifests.md) | Validate a versioned JobSpec for root inputs and default RunOptions. Use registered types and explicit repository bindings. Delegate execution to `run_input`. |
| M3 | [FEAT-0012](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0012/en.md) | [ADR-018](../adr/0018-serial-recorded-studies.md) | Preflight all roots before a serial study. Record each cell's value, error, run and receipt. Stop on persistence failure with a partial report. A retry creates a new invocation. |

The [packaging proposal](packaging-decision.md) required separate verification of
source archive headers and installation ownership under TASK-0002. The review
excluded publication, migration, automatic garbage collection and cross-platform
certification. See [ADR-105](../adr/0105-single-distribution.md) for current packaging.
