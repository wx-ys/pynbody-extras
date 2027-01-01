# Running a calculator

[简体中文](README.zh-CN.md) · [Calculators](../README.md) · [Maintenance](AGENTS.md)

Call `calc(sim)` for the value or `calc.run(sim)` to inspect execution.

```python
from pynbodyext.properties import ParamSum

calc = ParamSum("mass")
result = calc.run(sim, cache=False)
print(result.value, result.execution_tree)
```

`cache=False` disables the [per-run node cache](cache.py). A stored result can still satisfy the request.
With a [result store](../store/README.md), use `reuse=False` to recompute and save a new version.
With `Database`, use `mode="refresh"`. Keep the `store` and `database` options separate.

When loading [snapshot identities](logical_identity.py) with `ConfiguredSnapshotIdentity.from_json`,
use each field name once per JSON object. A repeated `timestep_id` raises `ValueError` even
if the values agree. Separate entries can bind the same normalized path to the same identity.

For repeated value-only calculations, reuse the recipe with `batch()`.
Each call validates the recipe and gets a fresh cache. Shared children can
still reuse a result within that call. Use `run()` for progress, persistence
or a report. The progress estimate counts a shared node once.

```python
with calc.batch() as measure:
    masses = [measure(part) for part in (sim.star, sim.dm)]
```

1. The [node entry point](../nodes/mixins.py) merges `RunOptions` with call-specific overrides, then chooses the identity provider and save policy.
2. [engine.execute](engine.py) captures the input before any transformations and calls `EvalEngine.run`. A store hit can return immediately. Otherwise [ExecutionContext](context.py) tracks nodes, cache activity and diagnostics.
3. [Transform scopes](transform_scope.py) restore the entry frame of each measurement, including during error handling. [Selection observations](selection_observations.py) record the particles used and the frame in which each measurement was made.
