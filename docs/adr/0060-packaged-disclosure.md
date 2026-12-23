# ADR-060 · A read-only discovery function in core

[简体中文](0060-packaged-disclosure.zh-CN.md) · [FEAT-0074](../work/FEAT-0074/en.md) · [Prior pilot](0059-progressive-disclosure.md)

**Proposed for human review.** Extend ADR-059 to an installed environment. External agents need one place to find reusable measurements and judge the cost of an extension.

## Decision

Expose `pynbodyext.disclose` via the root module's existing lazy attribute mechanism. Plain `import pynbodyext` still loads only the logger from within the package. Accessing the function loads the private reader in the root layer. Calling it opens the packaged resource using the standard library. Keep the lazy database and study handles, calculation graph, signatures, optional backends and native boundary unchanged.

Build a versioned, compressed JSON catalogue in the development environment. Record the action order and escalation criteria, link subjects to existing documentation and audited API owners, and retain default registry constraints. Distribute the generated resource in core so installed clients can inspect the same definitions without repository access or imports of scientific modules. Validate generation against the audited checkout and distribution file lists.

## Consequences

The caller chooses and verifies each step. Only explicit performance evidence warrants native work. Results are data, including any example code. There is no dispatch, plugin scan, snapshot inspection or automatic escalation. The tree controls reading order, independent of execution and persistence. Reading a single section bounds returned text. First use still loads a cached catalogue into memory.

Regenerate after editing indexed documents, entries, examples or declarations. Freshness checks compare decoded records so compression library changes alone do not invalidate the resource. Documentation gaps remain visible. A shipped catalogue cannot reflect user plugins or local changes made after packaging.
