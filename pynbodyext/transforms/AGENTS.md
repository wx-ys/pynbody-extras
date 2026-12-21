# Maintaining transformations

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Usage](README.md)

- Validate inputs such as the alignment direction in `prepare_params`. In `build_handle(sim, target, params)`, resolve the frame change for `target` and return a reversible handle. The input for parameter evaluation can differ from the affected particles.
- The [runtime](../calculate/runtime/transform_scope.py) unwinds handles in reverse order. Follow [ADR-022](../../docs/adr/0022-pipeline-transform-scopes.md). Preserve pre-existing transformations and stop subsequent branches if restoration fails. An explicit `NEVER` policy retains the changes.
- Check [periodic boundaries, offset types and reversal](../../tests/test_transforms_wrap.py) for wrapping changes. Test [branch order, exceptions and borrowed arrays](../../tests/test_pipeline_branch_scopes.py) for scope changes and [frame replay](../../tests/test_member_frames.py) for saved selections.
