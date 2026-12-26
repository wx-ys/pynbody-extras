## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 17:07 +08:00 — Codex @ Windows

- State: review
- Done: Drafted [ADR-056](../../adr/0056-simulation-imaging-and-figures.md) and its [Chinese version](../../adr/0056-simulation-imaging-and-figures.zh-CN.md) for issue #118. Compared the checkout at cc5fc78 with the local yt sources at 642a8cfd0. The change is documentation only.
- Next: Review the numerical layer, the precise call-time import for legacy display methods and the optional coordinate change independently. Start runtime work with archived compatibility fixtures and the layout extraction after review.
- Commands: Used `uv run --no-sync python` for distribution synchronization checks, Ruff, both Makefile mypy modes, import graphs, fast pytest, `scripts/render_index.py` and `scripts/check_docs.py`. Ran `uv lock --check`. The fast suite passed 5,439 tests with 70 deselected and 12 existing SQLite WAL and empty-selection warnings. Rechecked the 28 package-guide and work-item tests separately. The startup graph had no cycles. The full graph had three cyclic groups in calculate.nodes, database and plot.image.
- Failing test: The two target probes below fail on cc5fc78. These proposed requirements remain open for the implementation PRs. The documentation check detected the missing work-index row after allocation and passed after regeneration.
- Blockers: None for the draft. The full data and slow suite, other platforms and live database services were outside this documentation check.
- Files: The ADR pair, design index pair, SPIKE-0007 and generated work index.
- Env: Windows, CPython 3.11.15, NumPy 2.3.5, pynbody 2.8.0, Matplotlib 3.10.7 with Agg and UTF-8 enabled.

### Current measurements

Executed the current API examples in both languages. Each of the three
3 × 4 maps had surface-density units. The first Voronoi and binned rows
were [102, 104, 106, 108]. The first SPH sample was 337.2673971.
The artists shared one norm and the figure drew three panels and one bar.
The proposed layout and inset snippets are sketches.

Checked the off-centre example with the existing `Camera.to_dict` and
`Camera.from_dict` for an oblique normal (1, 2, 3) and north (0, 1, 0).
Preserving the original direction parameters reproduced both basis vectors
exactly. Projecting the child centre offset onto those axes gave (4, −2) kpc.
The local edge pairs (−2, 2) and (−1, 1) mapped to (2, 6) and (−3, −1)
in the parent. This verifies geometry only.

### Proposed import gate

Run in a fresh interpreter. The baseline loads both modules, while
`matplotlib.pyplot` and `sqlalchemy` remain unloaded.

```python
import sys
from pynbodyext import viz

assert "matplotlib" not in sys.modules
assert "pynbodyext.plot" not in sys.modules
```

### Proposed pixel gate

On the baseline the single artist covers (−0.5, 2.5, −0.5, 1.5) and
the panel covers (0, 3, 0, 2). All four bounds differ by half a pixel.

```python
import numpy as np
from pynbodyext import viz

image = viz.image(np.arange(6).reshape(2, 3))
single = image.display.draw()
panel = viz.panels({"m": image})["m"]
np.testing.assert_allclose(single.get_extent(), panel.artist.get_extent())
```

## 2026-12-23 — Decision accepted

The maintainer accepted ADR-056 including calculator and import migration,
and allowed changes to historical implementation paths. The probes above
describe `1ff5ab9`. See [FEAT-0068](../FEAT-0068/en.md) and
[PR #119](https://github.com/wx-ys/pynbody-extras/pull/119) for the implementation.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #119](https://github.com/wx-ys/pynbody-extras/pull/119) merged on 2026-12-23 at [`bdb3692`](https://github.com/wx-ys/pynbody-extras/commit/bdb3692519b268b02bdc587c4007dc6a80d60cb2).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
