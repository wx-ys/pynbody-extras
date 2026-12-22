## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 — Windows, CPython 3.11, uv workspace, MSVC

- Started from [#100](https://github.com/wx-ys/pynbody-extras/pull/100) at `1120f53458872f788f25280618b0a53225a52a86`. The decision in [ADR-048](../../adr/0048-conservative-mesh-interpolation.md) is proposed for human review.
- The first ten public API checks failed on absent entry points. The native checks initially lacked the sparse reductions, Sibson query and tetrahedral locator. Further tests exposed a previously nonzero weight at a translated decimal site, inconsistent diagonals on regular tetrahedral meshes and loss of tiny masses through unit conversion or voxel dilution. Fixed the underlying geometry and range checks.
- Use [the public guide](../../../pynbodyext/viz/README.md#natural-neighbors-and-dtfe) for direct and signed operation. A runtime MeshInterpolator keeps the spatial index. The registered voronoi_resample Post freezes only static inputs. The resulting VolumePlan feeds smoothing, scientific projections and replay. The measured grid uses ordinary VolumeData. No changes to existing projection signatures or stored products.
- The native Sibson algorithm intersects an inserted cell with old cells from the surviving faces and coalesces image IDs. The SciPy reference compares old and new volumes. For 96 random finite and periodic queries with 2–220 generators and scales from 1e-4 to 1e4, maximum absolute difference in weights was 2.17e-15. Finite clipping limits affine precision near walls. Many incident faces can be expensive. An exploratory 201-site collinear stress case with remote queries was stopped before completion.
- DTFE uses SciPy/Qhull for geometry, resolves consistent periodic images before summing tetrahedral volumes, then builds an owned native search tree for repeated sampling. A deterministic shear can break cospherical ties, followed by checks in the original geometry. Ambiguous inputs can raise. Full-rank finite data is required. A 96-site independent periodic integration checked vertex volumes and total mass against the 27-image reference to relative tolerance 1e-12. Periodic construction still needs the relevant images in memory. On 512 periodic sites and 8,192 random queries the median weight lookup took 5.66 ms native and 470.31 ms in the reference implementation over five alternating runs on two OpenMP threads. This excludes mesh construction.
- Explicit masses must be finite and nonnegative. Conservative output normalizes the volume-weighted interpolation coefficients independently for each site. A site with no supporting voxel center is deposited into its own voxel. Validate resolution for local accuracy. Empty point samples outside the finite DTFE hull are NaN. Unsupported voxels in the conservative remap start with zero mass. The complete input region is required. Point samples alone have no discrete mass guarantee.

### Reproduction

- Run `uv run --no-sync python benchmarks/compare/viz_reconstruction.py`. In a 1 × 2 × 3 kpc torus with 140 unequal masses, 4³ center sampling underestimated the total by 5.35% for natural neighbors and 7.35% for DTFE. Maximum absolute relative mass error for both conservative methods at 4³ and 12³ was 2.23e-16 or less. Results include discretization error in the sampled cases.
- Run `uv run --no-sync python examples/viz_interpolation.py testdata/arepo/agora_100.hdf5 --output comparison.png`. The two aligned scientific projections recovered the same 262,169,677.222 Msol as the 3,882 selected AGORA cells in a finite cutout. A separate 1,593-site test used a 5³ grid, reopened pinned HDF5 data through SQLite and checked both the volume and projected integrals at rtol 2e-12. These cutouts define new physical boundaries. They are not full simulation domains.
- Rebuilt the optional extension with `uv sync --frozen --offline --inexact --all-packages --all-extras --reinstall-package pynbodyext-core`. Windows fast suite 4,757 passed and 68 deselected. Full suite 4,825 passed in 322.03 seconds. Ten existing warnings concern SQLite WAL and an empty selection. Final focused interpolation, replay, imaging and layering checks passed 130 tests, including the follow-up mass range and translated origin cases. With the extension disabled, 54 focused tests passed, excluding native-only and data-backed cases. Standalone MSVC gravity, distribution versions, lockfile, Ruff, both mypy runs, package guides and bilingual docs checks passed. The guide code reproduced 1,176 Msol through both projections. Linux and macOS were not exercised.

## 2026-12-22 — Merge

Merged [#101](https://github.com/wx-ys/pynbody-extras/pull/101) as `7b4abdc28ccc97074f973aa427e0cbff7e01690a`. The memory, performance and collinear follow-up is [FEAT-0060](../FEAT-0060/en.md).
