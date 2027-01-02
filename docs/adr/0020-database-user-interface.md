# ADR-020: A unified Database user interface

Date: 2026-11-14

Status: **Accepted for implementation**.

## Context

Users currently compose ResultStore, AnalysisRepository, logical input registration,
loader bindings and run/result links themselves. The local onboarding examples
make this cost visible. The requested interface is calculate, save, browse and
reload, with optional automatic reuse, and may require refactoring.

## Proposed decision

Adopt Database as a deep module above the existing calculator/store/ORM seams.
Retain cc.run and the existing Result type. Add Result.save and navigable database
objects. Use one SQLite file by default, existing codecs/signatures/versioning,
and existing EvalEngine execution. Add dependency-free core protocols for
coordination and save delegation, with context-local configuration and lazy
Database imports. Extend existing input metadata to support path identities;
do not invent logical Simulation IDs from locations.

Capture persistent input descriptions and calculator signatures at high-level run
time, including for later explicit saves. Default file-backed high-level run to
snapshot_identity, while direct EvalEngine keeps its session default. Known
database-object cache hits precede any particle load. Auto/refresh preserve Run
records; deferred manual saves record save operations without inventing old Runs.

[Detailed proposal](../design/database-ux-2026-11-14.md)

## Relationship to current decisions

- ADR-006/007: preserve typed identity and immutable versions.
- ADR-008/009: extend logical-only ORM input registration to path inputs; do not
  silently convert keys.
- ADR-010: add built-in loading at the Database layer; retain explicit custom
  loader bindings and replace load-before-hit for the new interface.
- ADR-015/016: connect catalogue metadata to verified replay definitions; do not
  assume metadata alone identifies particles.
- The original install followed ADR-019. [ADR-105](0105-single-distribution.md) supersedes that packaging decision.

## Alternatives

More helper functions retain the user's orchestration burden. Making db.run the
main entry point splits the calculation vocabulary. A second workspace/artifact
framework duplicates existing scientific identity and execution ownership.

## Consequences

This is an interface and metadata refactor, not merely shorter tutorials. It
requires new core contracts, path-input support, save provenance, catalogue
adapters, load-free lookup and recovery tests. A single file does not promise
cross-layer atomic transactions. Implementation follows the authorization below and is validated by the
red/green evidence in FEAT-0013 through FEAT-0017. Existing low-level defaults
remain compatible; the new behavior is scoped to the Database interface.

## Implementation authorization

On 2026-11-14 the user instructed implementation and autonomous commit, pull and merge. This accepts the detailed design and core/ORM changes. Existing direct AnalysisRepository callers retain logical-only registration by default; Database opts into path support with allow_path_inputs=True.

### Import-layer implementation rule

`database` is above ORM and the scientific calculator classes. The only approved
upward public export is `pynbodyext.__getattr__('Database') -> pynbodyext.database`;
it is lazy and covered by a fresh-process SQLAlchemy import test. This is an
explicit extension of the package-layer contract; no core-to-database import is
allowed. The architecture test must classify the new layer rather than treating
new modules as package-root files.

## Verification

Independent reviews approved the core, ORM and catalogue integration after fixes. `make check` passed (1731 passed, 2 skipped, 7 deselected); `make test-all` passed (1738 passed, 2 skipped). The 52 new contracts cover saving, identity, context modes, replay, recovery, metadata-only browsing and path input compatibility. The runnable Tipsy example verifies reopened root, selection and halo hits without loader calls.
