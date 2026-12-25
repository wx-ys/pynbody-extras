# ADR-060 · A read-only discovery function in core

[简体中文](0060-packaged-disclosure.zh-CN.md) · [FEAT-0074](../work/FEAT-0074/en.md) · [Prior pilot](0059-progressive-disclosure.md)

**Historical design. [ADR-069](0069-flat-disclosure.md) supersedes the catalogue interface.** The core package
retains the lazy, read-only snapshot. For current queries use the [installed reader guide](../agent/disclosure.md).

## Decision

Expose `pynbodyext.disclose` via the root module's existing lazy attribute mechanism. Plain `import pynbodyext` still loads only the logger from within the package. Accessing the function loads the private reader in the root layer. Calling it opens the packaged resource using the standard library. Keep the lazy database and study handles, calculation graph, signatures, optional backends and native boundary unchanged.

Build a versioned, compressed JSON catalogue in the development environment. Record the action order and escalation criteria, link subjects to existing documentation and audited API owners, and retain default registry constraints. Distribute the generated resource in core so installed clients can inspect the same definitions without repository access or imports of scientific modules. Validate generation against the audited checkout and distribution file lists.

## Consequences

The caller chooses and verifies each step. Only explicit performance evidence warrants native work. Results are data, including any example code. There is no dispatch, plugin scan, snapshot inspection or automatic escalation. The tree controls reading order, independent of execution and persistence. Reading a single section bounds returned text. First use still loads a cached catalogue into memory.

Regenerate after editing indexed documents, entries, examples or declarations. Freshness checks compare decoded records so compression library changes alone do not invalidate the resource. Documentation gaps remain visible. A shipped catalogue cannot reflect user plugins or local changes made after packaging.

## Schema 2 amendment

[FEAT-0076](../work/FEAT-0076/en.md) defines the [installed levels](../agent/disclosure.md)
independently of ADR-059's original checkout pilot. L0 lists names. L1, the default,
adds summaries. L2 supplies contracts, L3 science, L4 examples and L5 implementation
and extension guidance. Selection stays independent of the five possible actions.
A client relying on an eager overview must request the relevant level explicitly.
Evidence implies L2. Keep named sections as a separate lookup. A compact map drops
metadata, so use a normal page for version checks and continuation offsets.

Publish only English records in the runtime catalogue. Keep paired guide sources for
contributors. Count each audited definition once, prefer public names for tools and
retain receiver spelling in class-scoped listings. This changes neither supported
imports nor the authoritative scientific implementation.
