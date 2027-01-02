# TASK-0038 · Simplify documentation and default installation

## Goal

Keep the English and Chinese landing pages short. Maintain Chinese translations for READMEs and user
guides, and maintain contributor material and development records in English.

## Reproduction

On d9a824ac, creating an item with only `--title-en` failed. The root project put
SQLAlchemy, PowerBin and cmyt behind extras. A second project required the same
core version plus SQLAlchemy and provided no importable files.

## Acceptance criteria

- Both root READMEs offer installation, one runnable 30-second example and core links.
- Keep usage guides discoverable and move longer examples out of the landing page.
- Create, validate, list and archive work in English. Preserve IDs, promotion checks,
  seven-day retention, links to Git, and protection against concurrent changes.
- Make the root the sole source of runtime requirements. Keep one distribution
  named pynbodyext, remove the metadata member and include storage and imaging
  by default. Drop the two extras and keep other extras usable.
- Explain ownership and verify the wheel and sdist, imports, default dependencies,
  the lock, guide links, catalogue and the repository checks.

## Scope

Keep the existing import tree, version source, lazy imports,
scientific definitions and stored identities. No release or registry changes.

## Outcome

The [single distribution](../../adr/0105-single-distribution.md) retains the
original import tree. Both landing pages use the same standalone measurement.
The [longer walkthrough](../../first_measurement.md) keeps the original radius
and image examples executable. The [work process](../../README.md#work-items-and-handoff)
uses an English specification and handoff with one monthly index. Previous
commits preserve the original translations and evidence.
