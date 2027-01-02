# ADR-046 · Shared ray traversal and camera time

Original proposal · FEAT-0057 · Implementation merged · [PR #99](https://github.com/wx-ys/pynbody-extras/pull/99)

## Decision

Keep the existing View settings, Observation result and signed Post. When several quantities are requested, the plot layer traces one bounded batch at a time. All scalar reductions and the optional linear render consume the same ordered cell segments. Keep the existing per-geometry field and weight rules. The optional C++ reducer fuses constant-field moments across maps. Affine reconstruction retains the existing exact piecewise moment operations and the render's midpoint sampling. Opaque gas never truncates the scientific path. Keep the independent operations as reference implementations.

Pair already defined camera poses with explicit physical sample times. Resolve time to a snapshot or a pair of bracketing snapshots without opening volumes. Render both sides at the requested pose and transfer before any display blend. Retain source indices and fractions in EvolutionFrame. Reuse the existing frame codec and Database summary. A schedule contains runtime sources and loaders and stays outside portable calculator settings. Keep physical measurements on actual volumes.
