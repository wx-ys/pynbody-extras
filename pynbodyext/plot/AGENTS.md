# Maintaining plots

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Image operations](image/AGENTS.md)

- [Merger tree layout](merger_tree.py) uses the read-only protocol for nodes, progenitors and main branches. [SubLink](../sublink.py) owns topology validation and pointer resolution. Keep traversal iterative so a branch can exceed the Python recursion limit.
- Finish layout before drawing. Reuse the caller's `ax` when supplied. Importing the layout function must leave `pyplot`, calculators and the database unloaded.
- [Layout and drawing tests](../../tests/test_plot_merger_tree.py) cover snapshot jumps, missing subtrees and edge order. [Runtime annotations](../../tests/test_galaxy_runtime_hints.py) exercise lazy imports in a fresh process.
