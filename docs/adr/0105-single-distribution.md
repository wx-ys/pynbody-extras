# ADR-105 · One pynbodyext distribution

2027-01-02 · TASK-0038 · Owner selected a single root project.
Supersedes the split installation in [ADR-019](0019-full-core-distribution-ownership.md)
and the distribution list in [ADR-012](0012-run-execution-context.md).

## Decision

The root project builds and installs `pynbodyext` directly from `pynbodyext/`.
It owns the Python modules, native extension, styles, typing marker and offline
catalogue. Keep the version in `pynbodyext/__init__.py`. With SQLAlchemy,
PowerBin and cmyt installed by default, a second distribution would duplicate
the installation choices. PostgreSQL still needs the `postgres` driver extra.
Keep database, adaptive binning and colour provider imports lazy.

## Upgrade from a split installation

Prefer a fresh environment. To reuse a pip environment, uninstall both old
distributions **before** installing from the new checkout. The previous core
wheel owns files at the same paths and could otherwise remove the new files.

```sh
python -m pip uninstall pynbodyext pynbodyext-core
python -m pip install -e .
python -m pip check
```

Replace requirements on the old distribution and remove the two obsolete extra
names. For a managed checkout run `uv sync --locked --all-extras` at the root.
New run contexts record the installed version of `pynbodyext`. Read existing
package maps verbatim, including any legacy keys. No remeasurement, database
migration or recipe rename is required. Check the sdist, wheel and isolated
installation with [the artifact checker](../../scripts/check_installation_artifacts.py).
