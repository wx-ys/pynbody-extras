# Working in this repository

[Owner map](pynbodyext/AGENTS.md) · [Checks](Makefile)

1. Start from a specification or ready issue. Read the relevant row in [CONTEXT](CONTEXT.md) and the [open item](docs/work/INDEX.md) metadata, the English specification and last handoff. For new work follow the [work process](docs/README.md#work-items-and-handoff). Use an independent branch and worktree.
2. Run `python scripts/locate.py SYMBOL` or [search a capability](docs/agent/locate.md). Read the local guide, applicable contract and tests. For native work see [C++](cpp/README.md).
3. Reproduce the failure. Change the owning declaration and its tests. Preserve scientific definitions, units, validity, recipe identity and pinned results. Record changes to requirements first. Calculator, native or import architecture needs a decision and human review.
4. Run focused tests, then [integration checks](tests/README.md) and `make check`. Run `make test-all` for data, native or public changes. Keep failing tests. Report both results and limits in the PR.
5. Update the work item, append a handoff and run `make docs-index`. Promote durable knowledge before completion. Never reuse an ID. Regenerate shared outputs after integration.

Work from the root in the managed `.venv`. Use `make setup` or `uv sync --locked --all-extras`.
Without Make use the [equivalent commands](Makefile) with `uv run --no-sync python`.
Pair user-facing READMEs and usage guides with `*.zh-CN.md`. Keep contributor guides, source files, design records, work items and history in English.
Keep dependency metadata and lock together. Exclude secrets, builds, data and environments.
