# Analysis guides and contributor records

[简体中文](README.zh-CN.md) · [Package map](../pynbodyext/README.md) · [Runnable examples](../examples/README.md) · [Design](design/README.md) · [Work items](#work-items-and-handoff)

[Look up a tool offline](agent/disclosure.md) · [Plan an analysis with an agent](agent/README.md) · [Scientific docstrings](agent/docstrings.md) · [Public API audit](agent/audit.md)

## Find a worked example

| What are you analysing? | Guides |
| --- | --- |
| First measurement | [Three stars in memory](../README.md#your-first-two-bins) · [Shell flux, shapes, profiles and SPH maps](particle_recipes.md) |
| Snapshot input | [Read an AREPO region](arepo.md) · [Select particles](../pynbodyext/filters/README.md) · [Choose a frame](../pynbodyext/transforms/README.md) |
| Galaxy structure and evolution | [Spin, binding and radial transport](galaxy_diagnostics.md) · [Disc stability, bar modes and fields](fields_and_dynamics.md) |
| Test-particle dynamics | [Fit a potential, integrate orbits and read a frequency map](orbits.md) |
| Angular momentum | [Decompose gravitational torques and audit exchange, transport and time integration](torque.md) |
| Phase-space mixing | [Measure six-dimensional density and follow excess mass by particle ID](phase_space.md) |
| Star formation and gas | [Star formation and feedback](formation_and_feedback.md) · [Hot gas and particle histories](gas_and_histories.md) · [Cloud stability and surface transport](gas_dynamics.md) |
| Gas chemistry | [Ionization, self-shielding, molecules and cooling](thermochemistry.md) |
| Observations | [Environments and spectra](environments_and_spectra.md) · [Projected signals, flows and conditional statistics](observations_and_flows.md) |
| Large-scale structure | [Cosmic web classification, tidal anisotropy and spin alignment](cosmic_web.md) |
| Filaments | [Extract skeletons, match tracers and measure profiles and transport](filaments.md) |
| Halo outskirts | [Density steepening, first apocentres and particle populations](splashback.md) |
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

This directory is the shared record for work that crosses devices, sessions, or
agents. A new contributor should be able to pick up a task without reading a
chat log.

Use [Open work](work/INDEX.md) for outstanding tasks and [the design guide](design/README.md) for current decisions and historical proposals.
The index omits `done` and `archived`. Completed records remain in [work](work/) during retention.
Find older results in [monthly history](history/README.md). All IDs stay reserved.

## Three records per work item

| Record | File | Purpose |
| --- | --- | --- |
| State | `meta.json` | Machine-readable identity and status. The single source of truth for `id`, `type`, `status`, `owner`, and `issue`. |
| Specification | `en.md` / `zh-CN.md` | Durable description of the requirement, with the same sections in both languages. |
| Handoff | `handoff.md` | Append-only operational log: what was done, what is next, commands, blockers. |

## Layout

```text
docs/work/
  INDEX.md                 # generated bilingual table
  _template/
    meta.json
    en.md
    zh-CN.md
    handoff.md
  BUG-0001/
    meta.json
    en.md
    zh-CN.md
    handoff.md
```

IDs are global and never reused: `REQ-*`, `FEAT-*`, `BUG-*`, `TASK-*`, `SPIKE-*`.
The directory name is the ID; the title lives in `meta.json`. This keeps paths
stable when a title changes.

## Create a work item

```bash
make work-item TYPE=bug \
  TITLE_EN="Short English title" \
  TITLE_ZH="<Chinese title>"
```

Then fill in both language files and the acceptance criteria. The item starts as
`draft`.

## Status

```text
draft -> ready -> in-progress -> review -> done
                    |  ^
                    v  |
                  blocked
```

| Status | Meaning |
| --- | --- |
| `draft` | Idea; needs triage or detail. |
| `ready` | Acceptance criteria and test plan are complete; an agent can start. |
| `in-progress` | Someone is working on it. |
| `blocked` | Waiting on an external decision or dependency. |
| `review` | A pull request is open. |
| `done` | Merged and verified. |
| `archived` | No longer relevant. |

Status lives only in `meta.json`; do not duplicate it in `en.md` or `zh-CN.md`.

## Workflow

1. Create or link a GitHub issue. Put its number in `meta.json.issue`.
2. Create the work item and write both language files.
3. For a bug, reproduce it and record the actual and expected output.
4. Write the failing test before changing implementation code.
5. Implement the smallest fix and run `make check`. Run `make test-all` for data paths,
   native code or public behaviour. After editing packaged guides, run
   `uv run --no-sync python scripts/refresh_disclosure.py` before checking the catalogue.
6. Set `status` to `review`, append a `handoff.md` entry, and open a PR.
7. Update both languages in the same PR.

## Completing and archiving

1. Set `meta.json.status` to `done`, fill `completed`, `resolution`, and `pr`.
2. Add an `Outcome` section to both language files and tick every acceptance
   criterion.
3. Append a final `handoff.md` entry with the verification evidence.
4. Commit the completed item (**Commit A**). It must exist in that commit
   before archiving.
5. Keep it in `docs/work/` until the next release or for 30 days, so it can be
   reopened without restoring files.
6. Check for links to the directory. Point historical references at Commit A and current
   instructions at maintained guides. The script checks the committed state and date format.
   Check the retention period yourself before running it.

   ```bash
   make archive-item ID=BUG-0001
   ```

   The command appends one row to `docs/history/YYYY-MM.md` and
   `docs/history/YYYY-MM.zh-CN.md`, pointing at Commit A, then deletes the
   work-item directory and regenerates `docs/work/INDEX.md`.
7. Review and commit the history row plus the deletion (**Commit B**).

The history link must point at Commit A, because Commit B no longer contains
the work item. IDs are never reused: a reopened item gets a new ID and lists the
old one in `related`.

## Handoff protocol

Append a new section; do not rewrite earlier entries:

```markdown
## 2026-10-20 14:30 +08:00 — agent-name @ device

- State: in-progress
- Done: ...
- Next: ...
- Commands: ...
- Failing test: ...
- Blockers: ...
- Files: ...
- Env: Python ... / uv ... / pynbody ...
```

Field names stay in English so tools can parse them; the prose may be in either
language. Never put tokens, absolute home paths, or machine-specific credentials
in a handoff.

## Bilingual policy

- Use English for default guides and source introductions. Put Chinese translations in sibling `*.zh-CN.md` files. Link each pair and prefer the reader's language when linking to other guides.
- Use `README` for usage and navigation, `AGENTS` for maintenance boundaries and tests, `REFERENCE` for contracts and `MIGRATION` for upgrade paths.
- Work items retain `en.md` and `zh-CN.md`. Preserve the formats of generated indexes, recorded decisions and handoff logs.
- Keep code identifiers, API names, and commands in English in both files.
- `en.md` and `zh-CN.md` must be updated in the same change.
- `docs-check` enforces pairing, IDs, status values, and index freshness; it
  cannot judge translation quality.
- When a requirement changes, update the acceptance criteria in both languages
  before changing implementation code.

## Commands

```bash
make work-item TYPE=bug TITLE_EN="..." TITLE_ZH="..."
make docs-index     # regenerate docs/work/INDEX.md
make docs-check     # validate pairs, metadata, and index freshness
make archive-item ID=BUG-0001
```
