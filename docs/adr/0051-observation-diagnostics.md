# ADR-051 · Observation diagnostics and input selection

Original proposal · FEAT-0062 · Implementation merged · [PR #104](https://github.com/wx-ys/pynbody-extras/pull/104)

Extend the existing versioned View with additive scalar modes. Leave historical requests, output names and fingerprints unchanged. For each batch, combine positive finite path weights with finite samples. Compute dispersion using centered values. Peak depth is the midpoint of the first maximal constant segment measured from the camera near plane. Refuse unsupported statistics on reconstructed fields. An exact scalar projection must be independent of the render.

Keep physical camera and plotting adapters in viz. Measured LeafGrid results retain their existing tree geometry and produce ordered crossings through the same traversal as leaf_ray. Share the projection reducer and emission integrator. The adapter is eager. Neither plot nor calculate imports properties. Only explicit plotting creates artists. Display state and event callbacks stay outside the calculator signature. Transfer diagnostics fix other fields explicitly and distinguish grey gas absorption from the foreground stellar dust model.

A detector window stores its global pixel offsets and camera alongside physical edges. Read only selected outputs and explicitly decimate for preview. A subwindow is not an Observation with a changed camera. Preserve full reads and file integrity checks.

Inspect and read AREPO snapshots as an opt-in scientific input adapter. Keep raw dataset conventions outside the generic HDF5 reader and calculator execution. Use explicit cosmological scaling and particle-center selection. Do not infer a halo ID, silently cut Voronoi generators, or change Study planning. Keep yt out of the runtime dependency graph.
