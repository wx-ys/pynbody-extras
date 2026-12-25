# Maintaining numerical kernels

[简体中文](AGENTS.zh-CN.md) · [Parent guide](../AGENTS.md) · [Module map](README.md) · [ADR-067](../../docs/adr/0067-framework-boundaries.md)

1. Work on explicit numerical inputs. Keep imports independent of calculate,
   extensions, imaging, products, visualization and storage. Use the
   [utility layer](../util/AGENTS.md) for common unit and particle checks.
2. Keep particle membership, axes, query caches and conversions from stored
   columns in [bins](../calculate/bins/AGENTS.md). Keep calculator configuration,
   registration and recipe construction in the [host or provider](../extensions/AGENTS.md).
3. Test the shared routine on its own and via its live and detached callers.
   Check units, empty selections, masks, boundary inclusion and rounding.
   Run [kernel tests](../../tests/test_numerical_kernels.py) and
   [dependency checks](../../tests/test_package_layers_contract.py).
