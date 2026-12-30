# Analysis guides and contributor records

[简体中文](README.zh-CN.md) · [Package map](../pynbodyext/README.md) · [Runnable examples](../examples/README.md) · [Design](design/README.md) · [Work items](#work-items-and-handoff)

[Look up a tool offline](agent/disclosure.md) · [Plan an analysis with an agent](agent/README.md) · [Scientific docstrings](agent/docstrings.md) · [Public API audit](agent/audit.md)

## Find a worked example

| What are you analysing? | Guides |
| --- | --- |
| First measurement | [Three stars in memory](../README.md#your-first-two-bins) · [Shell flux, shapes, profiles and SPH maps](particle_recipes.md) |
| Snapshot input | [Read an AREPO region](arepo.md) · [Select particles](../pynbodyext/filters/README.md) · [Choose a frame](../pynbodyext/transforms/README.md) |
| Galaxy structure and evolution | [Spin, binding and radial transport](galaxy_diagnostics.md) · [Disc stability, bar modes and fields](fields_and_dynamics.md) |
| Particle gravity | [Choose a boundary, solver and softening law](../pynbodyext/gravity/README.md) · [Evaluate a fixed field](../examples/gravity_solvers.py) |
| Adaptive potentials | [Select and screen a field](adaptive_potential.md) · [Accuracy and performance](adaptive_validation.md) |
| Tensor virial analysis | [Support by source, rotating figures and gas transport in a fixed volume](tensor_virial.md) |
| Test-particle dynamics | [Fit a potential, integrate orbits and read a frequency map](orbits.md) |
| Stellar orbits | [Actions, angles and guiding centres](actions.md) · [Measure radial migration](migration.md) |
| Orbit superposition | [Build a library, fit weights and test degeneracy](schwarzschild.md) · [Controls and costs](schwarzschild_performance.md) |
| Stellar components | [Measure equal-energy circularity, classify stars and track their IDs](stellar_decomposition.md) |
| Stellar maps | [Compare projections, orbital coordinates and population budgets](stellar_maps.md) |
| Angular momentum | [Decompose gravitational torques and audit exchange, transport and time integration](torque.md) |
| Phase-space mixing | [Measure six-dimensional density and follow excess mass by particle ID](phase_space.md) |
| Star formation and gas | [Star formation and feedback](formation_and_feedback.md) · [Hot gas and particle histories](gas_and_histories.md) · [Cloud stability and surface transport](gas_dynamics.md) |
| Gas chemistry | [Ionization, self-shielding, molecules and cooling](thermochemistry.md) |
| Observations | [Environments and spectra](environments_and_spectra.md) · [Projected signals, flows and conditional statistics](observations_and_flows.md) |
| Large-scale structure | [Cosmic web classification, tidal anisotropy and spin alignment](cosmic_web.md) |
| Filaments | [Extract skeletons, match tracers and measure profiles and transport](filaments.md) |
| Halo outskirts | [Density steepening, first apocentres and particle populations](splashback.md) |
| Component detection | [Calibrate false positives, completeness and parameter intervals with correlated noise](photometric_calibration.md) |
| Photometric decomposition | [Fit projected mass or several light bands and compare aperture and total fractions](photometric_decomposition.md) |
| Synthetic imaging | [Optically thin X-ray maps](xray_maps.md) · [Fit elliptical isophotes](isophotes.md) · [Measure velocity rings](kinemetry.md) · [Compare observations in panels](observation_panels.md) |
| Gas visualization | [Shared projections and ordered volume rendering](volume_rendering.md) |
| Particle cameras | [RGB, streams and remote exploration](particle_rendering.md) · [Scaling](particle_scaling.md) · [Finite SPH rays](sph_cameras.md) · [Motion, camera rigs and frames](particle_motion.md) |
| Plot colours | [Field choices, project settings and source credits](plot_colors.md) |
| Vector fields | [Camera components](vector_views.md) · [Line integral convolution](line_integral_convolution.md) |
| Interactive observation | [Camera controls and replay](interactive_observations.md) · [SPH sampling](particle_previews.md) · [Threshold surfaces](threshold_surfaces.md) · [GPU previews](preview_effects.md) |
| Gas and stars | [Gradients, stellar absorption and time sequences](evolving_volumes.md) |
| Stellar photometry | [Cell mass, stellar populations and dust extinction](conservative_starlight.md) |
| Catalogues and large volumes | [Galaxy populations](galaxy_populations.md) · [Particle and catalogue measurements](simulation_measurements.md) · [Chunked profiles, grids and light cones](grids_and_lightcones.md) |
| Saved results | [Database, selections and studies](database.md) · [Result stores and replay](../pynbodyext/calculate/store/README.md) |

## Work items and handoff

Find unfinished work in the [queue](work/INDEX.md). Read only its `meta.json`,
paired specifications and latest handoff entry. Search [work](work/) for recent
completions or use the [ID index](history/README.md) to retrieve older detail from Git.

### Start or resume

```bash
make work-item TYPE=bug TITLE_EN="Short English title" TITLE_ZH="<Chinese title>"
make docs-index
```

- Use an issue or specification and record the issue number if available. The directory name is permanent. The allocator checks retained IDs and both monthly indexes even in a shallow clone. It atomically reserves a number in the shared Git directory before writing. A failed creation can leave a gap.
- Use the latest main. Separate clones cannot see each other's unpublished reservations. Reconcile additions before integration and allocate a fresh ID on conflict. Never fill gaps or reuse an old ID. Reopen as a new item and put the previous ID in `related`.
- Update `meta.json` for identity, owner and status. Use `draft`, `ready`, `in-progress`, `blocked` or `review` while work remains. Keep the current goal, relevant facts, next step and acceptance criteria in `en.md` and `zh-CN.md`. Revise both before implementing a changed requirement.
- Follow the [test and review workflow](../AGENTS.md). Append dated entries to `handoff.md` using the [template fields](work/_template/handoff.md). Include failing and passing checks, next action and blockers. Omit secrets and machine-specific paths.

### Completing and archiving

1. After merge and verification, move durable decisions to the [design record](design/README.md), supported behavior to the owning reference, scientific justification and usage to guides, and reproducible evidence to tests, examples or benchmarks. Record remaining limits and migration advice at the same source. Keep language pairs linked. Use an ID or a fixed commit link for historical context.
2. Add outcomes to both specifications, close the acceptance criteria and append final evidence. Set `status` to `done` with `completed` (YYYY-MM-DD), `resolution`, `pr` when applicable and `promoted`. List repository-relative paths such as `["docs/database.md", "docs/database.zh-CN.md"]`. Use `[]` only after confirming nothing requires promotion. Commit the complete record.
3. Keep **seven calendar dates** in UTC+08. Completion on December 21 stays through December 27 and expires on December 28. Only `done` expires. An old `updated` date or a stale completion date cannot close unfinished work.
4. Run `make docs-index` during normal work. It refreshes the queue and removes expired, clean, committed records, recording only an ID index row per language pointing to Git. Review and commit the paired indexes and deletions together. Resolve uncommitted files or incoming links before retrying. Each successful retirement is independent.

| Operation | Project interpreter command |
| --- | --- |
| Refresh and clean (`make docs-index`) | `python scripts/archive_work_item.py --expired` |
| Inspect without writing (`make docs-check`) | `python scripts/check_docs.py` |
| Require no expired records (`make docs-retention`) | `python scripts/check_docs.py --check-retention` |
| Verify ID preservation against the integration tree | `python scripts/check_docs.py --base origin/main` |
| Refresh only the queue during edits | `python scripts/render_index.py` |

[Daily checks](../.github/workflows/work-retention.yml) enforce the date boundary independently.
PR checks report overdue items and reject lost IDs. The [retention tests](../tests/test_docs_work_items.py)
exercise the calendar, shallow clones, concurrent worktrees and recovery from interrupted writes.
