## 2027-01-02 — Codex, stage 4 grid and surface review

- State in progress on the independent branch based on #193. Read BUG-0034, the fixed-volume contract in FEAT-0093 and the kernel and provider guides. Recorded the decision and version impact in ADR-099 before implementation.
- Reproduced 29 failures among 31 initial controls. A float32 threshold converted in single precision linked cells across a bridge, a masked wrapper lost its unit, and a swapped square grid accepted the wrong labels. Borrowed face indices and hidden normals could reverse flux. A larger outward tetrahedron hid a smaller inward shell.
- Refined the layout test after two equivalent kpc to pc conversions differed by one representable value. Keep an absolute cell-width tolerance and reject a full-cell displacement even if it is one step. Preserved native scalar statistics after the existing filament conditioning test caught overbroad conversion.
- A translated two-shell test changed the volume from 9 to 9.00008138 kpc³ when moving the moment centre. Local tetrahedral volumes now drive both orientation and reported volume. A separate check returned 9 kpc³ for all 21 combinations of separation and centre.
- Three later controls exposed interpolation over negative density, contradictory velocity-channel metadata and missing scalar conversion factors. Reused the transport convention for simple mass flux and checked signed weights and masked samples separately.
- Commands included uv sync --locked --all-packages --all-extras, scripts/locate.py for GridClumps, IsoSurface, SurfaceTransport and VirialSurface, and pytest for the two regression modules and scientific consumers. The final focused run passed 597 tests, including 38 new cases.
- Next step is to complete the full regression and publish the grouped change for review. No blockers.

## 2027-01-02 — Codex, integration

- State ready for review. Both specification languages, ADR-099, the grid, gas, filament, torque and virial guides, the generated catalogue and two regression modules are included. The implementation lives in the surface and clump kernels and their existing postprocessors.
- The full suite with data and slow tests used four disjoint groups across all 602 modules. a-d 2325 passed, e-o 3026 passed, p-r 2164 passed, s-z 3399 passed. Total 10914 passed, 11 skipped for optional pandas. The six modules passed all 101 tests with pandas 3.1.2. Local environment was Windows, Python 3.11.15, NumPy 2.3.5 and pynbody 2.8.0 with a fresh locked native build. No external PostgreSQL or other platform run locally.
- Distribution versions, uv lock, Ruff, both mypy checks, tests/import_graph.py against origin/main, scripts/check_docs.py, scripts/refresh_disclosure.py --check and scripts/build_disclosure.py --audit-docs passed. The generated reference audit covered 410 tools.
- A separate 512-shell control shuffled all faces and reversed one of the smallest shells. The outward flag changed while the sign of each supplied face was retained. The signed mass rates agreed with analytic divergence integrals within a relative error of 5e-10 for both windings.
- Next step is review of the recipe and recomputation table. No local blockers. Pinned results are unchanged. Inspect ambiguous geometry, uncalibrated units and support outside the supplied mesh separately.
