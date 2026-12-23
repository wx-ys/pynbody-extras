# Maintaining plots

[简体中文](AGENTS.zh-CN.md) · [Parent](../AGENTS.md) · [Usage](README.md) · [Image display](image/AGENTS.md) · [Numerical imaging](../imaging/AGENTS.md)

- Follow [ADR-056](../../docs/adr/0056-simulation-imaging-and-figures.md). Draw measured values without runtime imports of `calculate` or `viz`. [The adapter](_adapters.py) receives explicit display requests from `imaging._display`. [Camera-aware layers](../viz/layers.py) remain in `viz`.
- [Layout](panels/layout.py) separates panel IDs and fields. Keep the layout options in sync with [viz.panels](../viz/_panels.py). [Geometry](panels/geometry.py) handles regular grids, mosaics and caller-owned axes. Preserve explicit limits and labels.
- Keep [RGB pixels](../imaging/image/rgb.py) out of scalar scale fitting. Resolve [connections](panels/connections.py) in display coordinates at draw time. Test [mixed panels](../../tests/test_panel_rgb.py) and [links across axes](../../tests/test_panel_connections.py) after layout changes.
- [Partitions](panels/partition.py) share one detector. [Region templates](panels/regions.py) start at the top. Pixel labels follow native image order. Fit scales to whole fields before masking. Check [layer, inset and colour-bar tests](../../tests/test_panel_partition.py).
- Validate [scale groups](panels/scales.py), units and [colour-bar targets](panels/colorbars.py) before drawing. Bind each bar to its group's artist. Keep colour-bar axes out of `PanelGrid.axes` and expose the same bar under every member ID in `PanelGrid.colorbars`.
- [Layers](panels/layers.py) and [insets](panels/insets.py) use registered geometry and reuse measured pixels. Keep parent detector coordinates separate from inset axes fractions and local subview coordinates. Check [panels](../../tests/test_plot_panels.py) and [camera integration](../../tests/test_viz_panels.py).
- [Merger tree layout](merger_tree.py) uses the read-only node, progenitor and main branch protocol. [SubLink](../sublink.py) owns topology and pointers. Keep traversal iterative. Compute layout before drawing and reuse the caller's `ax`.
- Importing tree layout must leave pyplot, calculators and the database unloaded. Run [tree tests](../../tests/test_plot_merger_tree.py) for snapshot jumps, missing subtrees and edge order, and [runtime annotation tests](../../tests/test_galaxy_runtime_hints.py) for lazy imports.
