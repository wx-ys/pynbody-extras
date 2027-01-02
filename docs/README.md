# Analysis guides and contributor records

[简体中文](README.zh-CN.md) · [Package map](../pynbodyext/README.md) · [Runnable examples](../examples/README.md) · [Design](design/README.md) · [Work items](#work-items-and-handoff)

[Look up a tool offline](agent/disclosure.md) · [Plan an analysis with an agent](agent/README.md) · [Scientific docstrings](agent/docstrings.md) · [Public API audit](agent/audit.md)

## Find a worked example

| What are you analysing? | Guides |
| --- | --- |
| First measurement | [From three stars to a mass map](first_measurement.md) · [Shell flux, shapes, profiles and SPH maps](particle_recipes.md) |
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

Use the [queue](work/INDEX.md) to find open items and the [history index](history/README.md)
for retired IDs. Keep contributor instructions, decisions, work items and history in English.
Maintain English and Chinese versions of user-facing READMEs and analysis guides.

### Start or resume

```sh
make work-item TYPE=bug TITLE_EN="Short English title"
make docs-index
```

- Start from an issue or specification on the latest main in a separate worktree. The allocator
  reserves permanent IDs across linked worktrees and reads monthly history even in shallow clones.
  Independent clones can collide. Reconcile IDs before integration and never fill gaps or reuse an ID.
- Read `meta.json`, `en.md` and the latest `handoff.md` entry. Record the owner, issue and status
  in metadata. Choose `draft`, `ready`, `in-progress`, `blocked` or `review` for unfinished work.
  Link a previous item in `related` when reopening it under a fresh ID.
- Update goals and acceptance criteria in `en.md` before changing requirements. Follow the
  [review workflow](../AGENTS.md) and append [dated evidence](work/_template/handoff.md)
  with checks, failures, next steps and blockers. Omit secrets and local paths.

### Completing and archiving

1. After merge and verification, promote decisions to [design records](design/README.md),
   behavior to the owning reference and reproducible evidence to tests or examples.
   Cite temporary items by ID or permanent commit link.
2. Record the outcome in `en.md` and the final evidence in `handoff.md`. Set `status` to `done`,
   with `completed` (YYYY-MM-DD), `resolution`, `pr` if applicable and `promoted` listing
   maintained paths. Use `[]` only after checking that no promotion is needed. Commit the record.
3. Keep completed records for seven calendar dates in UTC+08. A December 21 completion
   expires December 28. Only `done` items expire.
4. Run `make docs-index` to refresh the queue and retire expired, clean, committed items.
   Commit the monthly index rows and deletions together. Resolve local changes and incoming
   links before retrying. Each successful retirement is independent.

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
