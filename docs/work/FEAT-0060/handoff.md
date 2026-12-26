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

- State: review
- Done: Merged [#101](https://github.com/wx-ys/pynbody-extras/pull/101) into main. Implemented spatial blocks with periodic star completion, compact C++ lookup and overlap clipping, plus exact axis-aligned line handling in both methods. Public sampler and recipe settings, signatures and stored products remain unchanged.
- Next: Human review of [ADR-049](../../adr/0049-periodic-mesh-memory.md), especially the halo certificate, matching of translated cells and independent ownership of the cached geometry.
- Commands: Rebuild via `uv sync --frozen --offline --inexact --all-packages --all-extras --reinstall-package pynbodyext-core`. Run `uv run --no-sync python -m pytest -q tests/test_viz_dtfe_memory.py tests/test_viz_dtfe_native.py tests/test_viz_sibson_performance.py tests/test_viz_mesh_lines.py` including slow cases.
- Failing test: Before implementation the forced-block test sent 15,088 points to Qhull at once and the compact binding was missing. One elongated-box Sibson query took 13.03 CPU seconds, exceeding the 5 second regression guard. The first blocking attempt sent 15,744 images of 700 thin-disc sites into one Qhull call. The 201-point line in a 0.01 × 1 × 2 box also failed DTFE with inconsistent periodic tetrahedra.
- Blockers: None for local validation. Large sparse neighborhoods or unresolved degeneracies may require the full halo. Peak memory still scales with the site and simplex counts. Finite DTFE still needs a three-dimensional hull.
- Files: [DTFE adapter](../../../pynbodyext/plot/volume/_dtfe.py), [native locator](../../../cpp/measurements/dtfe.cpp), [Sibson geometry](../../../cpp/measurements/voronoi.cpp), [benchmark](../../../benchmarks/compare/viz_mesh_scaling.py).
- Env: Windows x64, Python 3.11.15, NumPy 2.3.5, SciPy 1.16.3, MSVC with OpenMP. Other platforms were not exercised.

### Method

For each block use a sufficient halo from an upper bound on the largest empty sphere. Where a tighter neighborhood is useful, enclose the core and check the local circumspheres against the global periodic tree. Add offending generators and retry. A failed certificate can use the wider halo. Disjoint interior cells go straight to the packed table. Check boundary multiplicity before integrating the canonical cells. Shear only resolves ties and requires physical empty-sphere checks. Constrain any normalized site rounded up to a period to the last representable interior coordinate.

The native locator decodes image offsets in candidate leaves. The search tree uses float centers only to choose splitting order. Positions, bounds, determinants and interpolation use double precision. Sibson clips the inserted cell for small neighborhoods. Above 40 faces, clip original cells by the query bisector and its periodic walls. A strictly axis-aligned line has rectangular old cells, allowing direct clipping of a disjoint partition with no face-pair search. Reconstruct the periodic DTFE prisms with the same diagonal pattern on adjacent faces.

### Scaling measurements

Run the [benchmark](../../../benchmarks/compare/viz_mesh_scaling.py) from the project root via `uv run --no-sync python`. Repeat with `--source` pointing to the extracted #101 main tree and its matching built extension. Each measurement starts a fresh interpreter and checks both module locations. Two OpenMP threads and one BLAS thread were requested. DTFE uses one run per size and `--case dtfe --sites N --queries 16384`. Peak working set includes imports, the input, the native locator and temporary allocations. Construction starts from a measured Voronoi volume. Local times vary with machine load.

| Uniform periodic sites | #101 peak MiB | New peak MiB | Peak reduction | Build seconds, old → new | Sample ms, old → new |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 608.2 | 236.0 | 61.2% | 8.93 → 6.20 | 37.14 → 22.07 |
| 300,000 | 1,208.7 | 372.5 | 69.2% | 19.94 → 21.79 | 29.60 → 37.06 |
| 1,000,000 | unmeasured | 928.6 | — | 91.06 new | 64.22 new |

The new runs peaked at 141.7, 170.5 and 252.5 MiB before interpolation respectively. At one million sites the relative error in the density times basis volume integral was 2.00e-15 and the largest relative discrepancy for the eight translated sample checks was 2.52e-14. The 300,000-site run was slower for construction and lookup. Do not extrapolate a universal speed ratio.

| Sibson case | #101 median ms | New median ms |
| --- | ---: | ---: |
| `--case sibson --sites 2000 --queries 512 --repeats 3` | 74.083 | 55.467 |
| `--case collinear --queries 1 --repeats 3` | 9,123.003 | 0.716 |

The second row is a single off-axis query in the 201-generator periodic 0.01 × 1 × 2 box. It measures a specific high-degree geometry. The constant-field check had absolute error 2.22e-16 in the new run.

### Scientific validation

- Replayed the 108 configurations from the earlier timeout with seed 13880. The Cartesian product covers 3 box shapes, 6 particle counts, 2 boundary conditions and 3 intrinsic dimensions. All 1,728 points were compared with volume losses after rebuilding the cells. Maximum absolute weight difference was 1.08e-14, with 2.78e-15 for 864 translations and 2.19e-15 for 72 small independent SciPy checks. The committed slow test checks all rows for positivity and normalization and rebuilds all 16 queries of each 201-site line, plus four queries per other configuration.
- At 16,385 evenly spaced sites in a 0.01 × 1 × 2 box, each of 16 off-axis queries had all 16,385 positive Sibson weights. DTFE samples matched periodic linear interpolation. The 201-site cases cover all three axes, analytical prism volumes, shifted nonuniform grids, and exact slab weights checked by inserting sites. Diagonal, nearly collinear, thin-disc, shell and strongly clustered cases exercise the general geometry.
- Compared both versions on the same 24,000 sites in a 1.25 × 1.5 × 2.25 box. Seed 69317 generated uniform sites followed by lognormal masses with sigma 1.8 and every twelfth mass set to zero, then 4,096 uniform queries. Each axis used `(linspace(0, 1, n)**1.4 - 0.27) * side` for n = 19, 20, 14 edges. With batch size 333 the conservative grids recovered the total 110,736.7001686 to a relative error of 4.45e-16 or less. The maximum absolute change divided by the maximum reference magnitude was below 1.3e-15 across densities, volumes and voxel grids. This tests full-domain remapping. Simple point samples have no discrete mass guarantee.

### Verification

Windows full suite passed 4,855 tests in 317.73 s. The fast suite passed 4,785 with 70 deselected. Ten existing warnings cover SQLite WAL and an empty particle selection. With the extension disabled, 65 focused tests passed with native and data cases excluded. Final targeted checks passed 40 tests including package guides and explicit midpoint owner checks. Standalone MSVC gravity tests, distribution versions, frozen lockfile, Ruff, both mypy runs and the bilingual documentation check passed.

## 2026-12-22 — Merge

Merged [#102](https://github.com/wx-ys/pynbody-extras/pull/102) as `3ecc7e36a227433bbdd8c783c4905095399e0017`. [FEAT-0061](../FEAT-0061/en.md) continues work on geometry reuse and blockwise output.

## 2026-12-26 · Historical links

- Files: [`pynbodyext/plot/volume/_dtfe.py`](https://github.com/wx-ys/pynbody-extras/blob/3ecc7e36a227433bbdd8c783c4905095399e0017/pynbodyext/plot/volume/_dtfe.py)
