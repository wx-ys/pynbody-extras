# ADR-010: Explicit registered-snapshot loading

Date: 2026-11-09
Status: accepted — user approved explicit runtime bindings on 2026-11-09
Work item: FEAT-0004

## Context

ORM metadata, logical snapshot identities and pinned results are implemented.
DataLocation is inert metadata. Existing subset/halo index digests cannot rebuild
particle selection. The next increment should load registered roots and delegate
to the current calculator engine, retaining ADR-008/009 cache/recovery rules.

## Decision

Keep loader_id -> callable bindings in the repository process, explicitly provided
by project code. Pre-bind options there; reopen with equivalent bindings. Store
logical loader identity and location relations, not executable loader code or
parameters in this increment. No implicit default binding or location fallback.
One location is unambiguous; multiple locations require explicit selection.
Load local absolute paths/prefixes only, without an isfile precheck.

Add load_input returning the root and configured identity provider; add run_input
which commits running before loader IO and records the selected location on Run.
Validate root type, filename, transformation state and resulting logical identity.
Reuse the existing calculator/store/finalization path. Loading failure is a failed
run; metadata failure retains the explicit inspection/recovery seam. No ORM
transaction stays open across loader IO. Cache hits still load in this increment.

## Alternatives and consequences

Persisting a versioned declarative loader specification can improve portability,
but needs a parameter codec and reconstruction contract not yet selected.
The accepted runtime mapping is smaller and matches named-store configuration;
reproducibility depends on project code retaining equivalent bindings. loader_id
is a user assertion, not an automatic callable/configuration fingerprint.

Selection reconstruction, catalogues, remote transport and skip-load cache reads
remain separate work. Optional revision/manual refresh and no legacy migration
remain accepted requirements. No new dependency or core reverse import.

[API, error cases and acceptance criteria](https://github.com/wx-ys/pynbody-extras/blob/30d8098669518e78514a089fe3aa160aafa18af6/docs/work/FEAT-0004/en.md).
