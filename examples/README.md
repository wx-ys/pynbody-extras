# Runnable examples

[简体中文](README.zh-CN.md) · [Installation](../README.md#installation) · [Database guide](../docs/database.md)

Run these commands from the repository root after installing the full workspace.
Each example in the table builds a [four-particle snapshot](_snapshot.py) in a temporary directory
and prints the path so you can inspect the files. No simulation download is needed.

| Example | What to check |
| --- | --- |
| [save_results.py](save_results.py) | Save a total mass of 10 solar masses. Reopen the SQLite database and retrieve saved selections and haloes without loading particles again. |
| [follow_branch.py](follow_branch.py) | Keep the gap at snapshot 97 when exporting a SubLink history. Reuse one snapshot across two batches. |
| [compare_galaxies.py](compare_galaxies.py) | Align two simulated histories by redshift, plot merger trees and measure the shape of a synthetic galaxy and image. |

```sh
uv run --no-sync python examples/save_results.py
uv run --no-sync python examples/follow_branch.py
uv run --no-sync python examples/compare_galaxies.py
```

These replace `docs/database_quickstart.py`, `docs/branch_quickstart.py` and
`docs/galaxy_quickstart.py` in the same order. The assigned memberships and redshifts
are illustrative.

## Render an AREPO snapshot

[render_volume.py](render_volume.py) reads `testdata/arepo/agora_100.hdf5` and
compares a surface density map with an ordered velocity rendering. See the
[volume guide](../docs/volume_rendering.md) for units and viewing angles.

```sh
uv run --no-sync python examples/render_volume.py --output agora-volume.png
```
