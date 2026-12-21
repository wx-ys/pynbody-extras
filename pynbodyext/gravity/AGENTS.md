# Maintaining gravity solvers

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Usage](README.md)

- Share [`_prepare_gravity`](pyn_gravity.py) for snapshot and unit conversion. Keep tree options, caching and native calls in [base.py](base.py). Single-call overrides must preserve the default tree configuration.
- [Dependency checks](../util/deps.py) distinguish a missing extension from one that fails to load. Preserve the warning and reason in both cases. Check [native availability](../../tests/test_native_availability.py).
- Verify units and softening with [point masses](../../tests/test_pyn_gravity.py), compare tree and direct results in [solver tests](../../tests/test_gravity.py), and exercise [array ownership](../../tests/test_gravity_views.py). For [C++ solver](../../cpp/gravity/) changes follow the repository review and decision rules and run `make cpp-test`.
