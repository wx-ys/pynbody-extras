# Repository guide for agents

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guide](pynbodyext/AGENTS.md) · [Repository map](README.md#repository-map)

Start here for every task. Use English for `AGENTS.md`, `README.md`, source
introductions and default guides. Put Chinese translations in sibling
`*.zh-CN.md` files. Link the two versions and keep their instructions in sync.

## Before editing

1. Read [CONTEXT.md](CONTEXT.md) for shared terminology and architecture invariants. Use these terms in issues, tests and pull requests.
2. Locate the task in the [work index](docs/work/INDEX.md). Read its `meta.json`, `en.md`, `zh-CN.md` and the latest `handoff.md` entry. Follow the [work-item process](docs/README.md) for new work.
3. Read the tests for the affected area. They describe its public contract.
4. Follow the [package guide](pynbodyext/AGENTS.md) into the directories you will change and read the linked contracts. For native code also read the [C++ guide](cpp/README.md).

## Environment and checks

Use the uv-managed `.venv`. Never install project dependencies globally.
Run commands from the repository root. The [pytest fixtures](tests/conftest.py)
resolve `testdata/` there and request downloads only for data-backed tests.

| Command | Purpose |
| --- | --- |
| `make setup` | Install the pinned Python, all workspace extras and Git hooks |
| `make check` | Check distribution metadata, lockfile, Ruff, mypy, fast tests and documentation |
| `make test` | Exclude the `data` and `slow` markers |
| `make test-data` / `make test-all` | Run data-backed tests or the full suite. The first download is about 1.1 GB |
| `make cpp-test` | Run the native gravity tests with g++ |
| `make format` | Format `pynbodyext/` with Ruff |
| `make docs-index` / `make docs-check` | Regenerate the work index or validate pairs, metadata and index freshness |
| `make work-item TYPE=bug TITLE_EN="..." TITLE_ZH="..."` | Allocate an unused ID and create a bilingual specification |
| `make archive-item ID=BUG-0001` | Archive a completed item after retention |

On Windows, see [installation](README.md#installation) for UTF-8 and uv setup.
Without Make, run the corresponding [Makefile](Makefile) commands with
`uv run --no-sync python` in place of `$(PY)`. Check changes to guides with
`python -m pytest tests/test_package_guides.py`.

## Workflow

1. Start from a GitHub issue marked `ready-for-agent` or the specification that defines the requirement.
2. Express the acceptance criteria as a failing test. Run it and verify why it fails.
3. Implement the smallest change that passes. Keep existing tests intact. For a changed requirement, update the specification or ADR first and explain it in the PR.
4. Run `make check`. Also run `make test-all` for changes to data paths, native code or public behaviour.
5. Update both work-item specifications, set `meta.json.status`, append to `handoff.md` and regenerate the index. Open a PR using the template and include the failing and passing evidence.
6. Archive a `done` item only after the retention window. Link the history row to the last commit containing the complete work item.

GitHub Issues uses `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human` and `wontfix`.

## Guardrails

- Architecture changes in `pynbodyext/calculate/`, `cpp/` or the import layers require a recorded decision and human review. Ask when the architecture is ambiguous.
- Never edit a test just to make it pass. Never delete or skip a failing test without an explicit requirement change.
- Keep `testdata/`, `.venv/`, `build/`, `dist/`, coverage output and secrets out of commits.
- Keep work-item `en.md` and `zh-CN.md` paired. Check translation quality manually. Preserve generated bilingual indexes and append-only logs. Never reuse an ID, including an archived one.
- A new dependency requires updating `pyproject.toml` and `uv.lock` together.
