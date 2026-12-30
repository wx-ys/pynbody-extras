# Runnable examples

[简体中文](README.zh-CN.md) · [Installation](../README.md#installation) · [Database guide](../docs/database.md)

Run [your first analysis](first_analysis.py) with `uv run --no-sync python examples/first_analysis.py` from the checkout. This core-only example checks enclosed stellar mass, a discrete half-mass radius, principal axes, a mass map and recipe replay without a snapshot file or database.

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

## Measure filament profiles and flow rates

Run `uv run --no-sync python examples/filaments.py`. The [synthetic cylinder](filaments.py)
example extracts a ridge, matches a second tracer and checks axial transport
and lateral accretion. See the [guide](../docs/filaments.md) for geometry
errors, areas and sign conventions.

## Classify a periodic matter field

Run `uv run --no-sync python examples/cosmic_web.py`. The [periodic example](cosmic_web.py)
replays a single deposit for both tensor fields, checks all four web classes
and compares a spin with a filament axis. The [cosmic web guide](../docs/cosmic_web.md)
covers grid coverage, physical units and smoothing.

## Compare halo boundaries

Run `uv run --no-sync python examples/splashback.py`. The [example](splashback.py)
recovers a known truncated density law and measures first apocentres on a
separate ensemble of eccentric trajectories. See [halo boundaries](../docs/splashback.md)
for the sampling checks and a branch study workflow.

## Compare gravity at fixed points

With the native extension built, run
`uv run --no-sync python examples/gravity_solvers.py --threads 2`.
The [example](gravity_solvers.py) creates a synthetic unit cube, checks
the isolated tree and FMM against direct sums, then treats the same cube
as a complete periodic distribution. It compares two screened tree walks
and three mesh splits with direct Ewald sums. A separate density wave
checks the potential and acceleration of pure PM against their analytic
values. The example also checks image translations, matched targets and
physical units at a fixed epoch. See the [solver guide](../pynbodyext/gravity/README.md).

## Choose and validate a potential

Run `uv run --no-sync python examples/adaptive_potential.py --output .cache/abe-demo`.
The [example](adaptive_potential.py) compares two spherical bases with an analytic
reference and replays the selected model before integrating any tracers.
Use `--particles` and a fresh directory for a softened finite-particle check.
The [guide](../docs/adaptive_potential.md) explains failed budgets.

## Separate a velocity change from a change of reference

Run [actions_and_migration.py](actions_and_migration.py) with `uv run --no-sync python examples/actions_and_migration.py`. Compare 31 matched stars after 250 Myr. Four receive an imposed change of azimuthal velocity. Use the [migration guide](../docs/migration.md) to check both endpoint masses and the effect of the changing circular-speed curve.

Run `uv run --no-sync python examples/action_sections.py` to compare [section areas](action_sections.py) with exact actions. The [action guide](../docs/actions.md) explains which closed curves measure the ordinary oscillations.

## Reconstruct a potential and integrate orbits

[orbits.py](orbits.py) fits a synthetic triaxial galaxy, reloads the field and
integrates 24 test particles. Write the coefficients, frequency table and map
to a new directory with `uv run --no-sync python examples/orbits.py --output .cache/orbits-demo`.
Add `--direct` with native gravity to check the initial forces. See the
[orbit guide](../docs/orbits.md) for mixed components and rotating frames.

## Fit orbit weights in a fixed potential

The [tilted ring example](schwarzschild.py) uses independent phases for the target, fits one view and checks another. Choose a new directory and run `uv run --no-sync python examples/schwarzschild.py --output .cache/rings --convergence`. See [assumptions and identifiability](../docs/schwarzschild.md).

For a triaxial tracer with a known stationary distribution, run `uv run --no-sync python examples/schwarzschild_rotating.py --output .cache/rotating`. [The rotating example](schwarzschild_rotating.py) compares density, moment and velocity histogram fits against an independent detector.

## Separate deformation from gas transport

With native gravity available, run `uv run --no-sync python examples/tensor_virial.py --output .cache/virial`.
The [example](tensor_virial.py) writes a figure and NPZ to a new directory. Test cadence on a rotating bar, share gravity between stars and a halo, and check stress and flux signs with gas flowing through a fixed volume.
See [Tensor virial analysis](../docs/tensor_virial.md) for frames, errors and missing inputs.

## Measure torques and test the time sampling

Run `uv run --no-sync python examples/torque_budget.py --output .cache/torque-demo`
with native gravity. The [example](torque_budget.py) measures a signed gas map and
the total torque on each ring. A second experiment compares a softened binary
with an analytic time integral. The [guide](../docs/torque.md) explains the
measurement units and the difference between instantaneous and recorded terms.

## Track excess mass by stellar population

[phase_space.py](phase_space.py) changes the velocity scale of a fixed stellar
sample and adds a cold population. Run `uv run --no-sync python examples/phase_space.py`
to check the factor of eight in phase volume. The [mixing guide](../docs/phase_space.md)
explains reference masses, missing IDs and orbit selections.

## Compare a measured stellar decomposition

[stellar_maps.py](stellar_maps.py) creates a synthetic galaxy, measures it once and writes an overview, two aligned views, luminosity-weighted maps, a joint plot and a colour composite. Use a new output directory. See [units, masks and budgets](../docs/stellar_maps.md).

```sh
uv run --no-sync python examples/stellar_maps.py --output .cache/stellar-figures
```

## Measure a stellar bar from one snapshot

[stellar_bars.py](stellar_bars.py) builds 32 stars in four rings and one gas particle.
The stellar bar reaches 3.5 kpc. Its peak ring rotates at 30 km/s/kpc.
Compare this with the fixed Dehnen window and the inertia of the whole stellar
sample, then repeat the shape measurement from saved columns.
The [estimator guide](../docs/agent/bars.md) explains the different speeds
and why the automatic search reports too few particles.

```sh
uv run --no-sync python -X utf8 examples/stellar_bars.py
```

## Compare two epochs and zoom into one spiral arm

[particle_observations.py](particle_observations.py) compares per-particle colours, a second stellar layer and two finite SPH measurements. Run `uv run --no-sync python -X utf8 examples/particle_observations.py --output .cache/particles.png`. See the [worker and streaming guide](../docs/particle_rendering.md).

[imaging_panels.py](imaging_panels.py) uses a synthetic gas disc and needs no snapshot.
`epochs.png` compares surface density and density-weighted line-of-sight velocity
at two times with one colour bar per column. `zoom.png` compares the original
250 pc pixels with a new 50 pc sampling of the same 5 kpc square.
See [panels and registration](../docs/observation_panels.md).

```sh
uv run --no-sync python examples/imaging_panels.py --output-dir .cache/imaging-panels
```

## Place two detail panels beside one large map

[panel_mosaic.py](panel_mosaic.py) measures the synthetic disc once. The two
6 kpc crops show the original 50 pc pixels. In `mosaic`, `main` spans both rows
of maps and `cb` spans the bottom row. `cbar_axes={"main": "cb"}` places the
shared colour bar there. Adjust `paper_geometry` to set the small panel size,
gap and bar height in inches. It converts them to `figsize` and `gridspec_kw`
so the maps' outer edges stay aligned.

```sh
uv run --no-sync python examples/panel_mosaic.py --output .cache/panel-mosaic/left-large.png
```

## Show four physical quantities on one detector

[box_plot.py](box_plot.py) assigns each pixel to one of four maps with
`viz.partition`. Edit `REGIONS` from top to bottom to move the boundaries.
Each colour bar belongs to its layer and uses `bounds` in axes fractions.
[partition_layouts.py](partition_layouts.py) compares these regions with
quadrants and a circular centre. The circle uses `labels` in image `[y, x]`
order. GridSpec supplies three native axes and four external colour bars.
Both scripts default to the same synthetic fields and need no download.

```sh
uv run --no-sync python examples/box_plot.py --output .cache/partition/box.png
uv run --no-sync python examples/partition_layouts.py --output .cache/partition/layouts.png
```

For a real projection, replace the snapshot prefix below with your local one.
The [measurement helper](_box_maps.py) shifts and wraps a fresh TNG-style
snapshot, then projects the whole periodic box with `sph_render`. D and G
are dark matter and gas surface densities. T and B are mass-weighted gas
temperature and magnetic field magnitude. The example assumes that multiplying
the raw field magnitude by `2.6e-6` gives its value in `G h/a²`. Check this
factor and the shift for your simulation.

With `--snapshot`, `box_plot.py` uses `sampling="pynbody"`. The temperature
and magnetic field projections share a mass denominator when their effective
weights match. Use `--workers 4` for up to four independent field projections
or `--workers 1` for serial execution. Each image keeps its particle order.
The optional `--cache .cache/sph` stores verified smoothing lengths for
reuse when projecting the same particles at another resolution. For layout
changes, both scripts accept `--bundle` to redraw the saved arrays without
reading the snapshot.

```sh
uv run --no-sync python examples/box_plot.py --snapshot output/snapdir_099/snap_099 --resolution 1000 --workers 4 --cache .cache/sph --save-maps .cache/partition/maps.npz --output .cache/partition/box.pdf
uv run --no-sync python examples/partition_layouts.py --bundle .cache/partition/maps.npz --output .cache/partition/compare.png
```

## Follow a halo from the box to the central galaxy

[zoom_panels.py](zoom_panels.py) puts four scalar surface-density maps and
two pre-coloured stellar images in one 3 × 4 `mosaic`. It fits logarithmic
colour scales only to the scalar maps. `grid.connect` joins the facing
corners of the orange selection boxes and draws the external tangents to
the two white halo circles. The default data and mass labels are synthetic.

```sh
uv run --no-sync python examples/zoom_panels.py --output .cache/zoom/panels.png
```

For a TNG50 zoom-in snapshot, check the box shift and selection in the
[measurement helper](_zoom_maps.py) before using a different target. The
orange rectangle marks the selected cuboid. The wider 5 cMpc/h view
reprojects the same slab at finer spacing. The halo radius uses 200 times
the cosmic mean matter density. The group panel shows the stellar, gas and
dynamical black-hole particle masses within one eighth of that radius.
The dust-free I/V/U images exclude wind particles with nonpositive formation
scale factors. The 50 proper kpc view looks along the mean of the individual
unit angular momenta within 5 proper kpc, preferring gas and retaining bulk
motion.

All six projections use full resolution by default. With `--snapshot`,
`--approximate` restores the earlier multilevel sampling for the zoom,
halo and both stellar images. The box and slab stay at full resolution.
Both modes use the same particles and retain the depth cuts on the zoom
and halo. Indexed slab arrays are reused only within each translated frame.
New snapshot bundles record the `approximate` flag. Use `--bundle` to replay
the saved images and geometry, including older bundles without that flag.

```sh
uv run --no-sync python examples/zoom_panels.py --snapshot output/snapdir_099/snap_099 --resolution 1000 --save-maps .cache/zoom/maps.npz --output .cache/zoom/frame.png
uv run --no-sync python examples/zoom_panels.py --snapshot output/snapdir_099/snap_099 --approximate --output .cache/zoom/approximate.png
uv run --no-sync python examples/zoom_panels.py --bundle .cache/zoom/maps.npz --output .cache/zoom/frame.pdf
```

## Compare colours on one spiral disc

With the `image` extra, [compare four density maps](viz_colors.py) at fixed limits alongside velocity and azimuth. The [colour guide](../docs/plot_colors.md) lists sources. Pass `--colors examples/colors.json` to `viz_explore.py` or `viz_arepo.py` to share the [same settings](colors.json).

```sh
uv run --no-sync python -X utf8 examples/viz_colors.py --output .cache/colors.png
```

## Rotate a disc and save the camera

[viz_explore.py](viz_explore.py) generates an inclined disc, links surface density to the velocity map and verifies a saved pose. See the [controls and physical conventions](../docs/interactive_observations.md).

```sh
uv run --no-sync python examples/viz_explore.py --output disc.png --recipe view.json
uv run --no-sync python examples/viz_explore.py --replay view.json --output replay.png
```

## Track galaxies and move the camera

[Track a synthetic disk](viz_tracking.py) across three snapshots with the
`store` extra. The upper row shows a fixed field of view. Each rectangle
marks the lower row's camera, centered on the mass measured by a branch
Study. The script compares these centers with a SubLink catalogue lookup
and a tracer identified by particle ID. It reads the saved Bin3D volumes
from a temporary database. No simulation download is needed.

```sh
uv run --no-sync python examples/viz_tracking.py --output tracking.png
```

To [film an analytic spiral](viz_tracking_movie.py) at 121 successive epochs,
put FFmpeg with libx264 on PATH. The script loads a 3-D grid at each
physical time and projects it through a fixed camera and a SubLink follow camera.

```sh
uv run --no-sync python examples/viz_tracking_movie.py --output tracking.mp4
```

Try [a moving camera on synthetic volumes](viz_timeline.py) with no data download.
The upper maps measure three physical epochs. The five RGB views include two
linear dissolves. The script checks the RGB at every exact epoch against a
single observation with simultaneous physical projections.

```sh
uv run --no-sync python examples/viz_timeline.py --output timeline.png
```

## Synthesize X-ray surface brightness

The [three-band example](viz_xray.py) needs a local APEC v3 table and physical center. See the [camera guide](../docs/xray_maps.md) for the temperature model, validity range and ideal photon counts.

```sh
uv run --no-sync python examples/viz_xray.py snapdir_099 apec_emissivity_v3.h5 --center 1000 2000 3000 --output gas-xray.png
```

## Render an AREPO snapshot

[Map gas kinematics](viz_arepo.py) in a periodic cosmological snapshot. Replace
the example directory, center (physical kpc) and bulk velocity (km/s) with
your own. The camera looks along `--normal` with projected `--north` up.
The script checks that omitted Voronoi generators cannot reach the camera cube.
It shows gas surface density, mean velocity, velocity dispersion and the
midpoint of the first densest cell along each ray.

```sh
uv run --no-sync python examples/viz_arepo.py snapdir_099 --center 1000 2000 3000 --bulk 0 0 0 --normal 0 -1 0 --north 0 0 1 --width 22 --resolution 401 --output gas.png
```

Add `--tiles gas.h5` to write the six scientific maps to a new file. Use `viz.TileBrowser("gas.h5", "sigma_v")` to browse the line-of-sight dispersion.

[Compare natural neighbors with DTFE](viz_interpolation.py) on a finite subset of the AGORA gas.
The upper panels sample density at z = 0 relative to the stellar median.
The lower panels integrate conservative density grids and check the recovered mass.
Use the native build for the full-size example. The cutout defines a new boundary.

```sh
uv run --no-sync python examples/viz_interpolation.py testdata/arepo/agora_100.hdf5 --output interpolation.png
```

[Inspect a Voronoi slice](viz_mesh.py) at the median stellar z coordinate in the AGORA example.
The central ray samples the same gas with and without gradients. The inverse distance
map is a diagnostic and can change the integrated mass.

```sh
uv run --no-sync python examples/viz_mesh.py testdata/arepo/agora_100.hdf5 --output mesh.png
```

[Observe the AGORA disk](viz_observation.py) with one camera. Save surface density,
density-weighted line-of-sight velocity and linear RGB in SQLite and HDF5. Reopen
the files and compare Gini measurements after a 450 pc PSF against replayed
recipes. Use the `store` extra and a new output directory. See the
[visualization guide](../pynbodyext/viz/README.md).

```sh
uv run --no-sync python examples/viz_observation.py --output agora-observation
```

[render_volume.py](render_volume.py) reads `testdata/arepo/agora_100.hdf5` and
compares a surface density map with an ordered velocity rendering. See the
[volume guide](../docs/volume_rendering.md) for units and viewing angles.

```sh
uv run --no-sync python examples/render_volume.py --output agora-volume.png
uv run --no-sync python examples/volume_posts.py --output agora-posts.png
```

[volume_posts.py](volume_posts.py) compares two gas columns at the same
inclination and physical scale. The left panel smooths a CIC grid, the
middle panel replays a direct Voronoi projection and the right panel uses
an illustrative velocity render with a PSF and per-channel gains. The two
columns use different density estimates, so their small-scale structure differs.

## Orbit the Voronoi cells

[animate_volume.py](animate_volume.py) traces all gas generators of the same
snapshot and streams frames in camera order. For MP4 output put FFmpeg with
libx264 on PATH. The first command in the [orbit guide](../docs/volume_rendering.md#stream-an-orbit)
also works without an encoder when used after its Voronoi example.

```sh
uv run --no-sync python examples/animate_volume.py --frames 144 --fps 24 --workers 5 --output agora-orbit.mp4
```

Use [evolve_volume.py](evolve_volume.py) for reconstructed gas and attenuated
stellar sources in the same view. Start with one snapshot. To follow a
run in time, pass [multiple snapshots](../docs/evolving_volumes.md).

```sh
uv run --no-sync python examples/evolve_volume.py testdata/arepo/agora_100.hdf5 --output agora-joint
```

[render_stellar_dust.py](render_stellar_dust.py) compares intrinsic and
extincted stellar populations through a mass-conserving Voronoi reconstruction.
Check the [assumptions and SSP grid limits](../docs/conservative_starlight.md).

```sh
uv run --no-sync python examples/render_stellar_dust.py testdata/arepo/agora_100.hdf5 --width 512 --output agora-ssp
```

## Classify stars and track their membership

Run `uv run --no-sync python examples/stellar_decomposition.py` to reproduce
the [two-epoch example](stellar_decomposition.py). It fits all mass, selects a disk,
checks stellar ages and closes both endpoint budgets. The [guide](../docs/stellar_decomposition.md)
explains conditional probabilities and how to test for classification changes.

## Compare projected structures in two bands

Run `uv run --no-sync python examples/photometric_decomposition.py`.
The [example](photometric_decomposition.py) predicts two detector responses,
draws paired noise realizations, compares disk and bulge-plus-disk fits and
checks aperture fractions. See the [guide](../docs/photometric_decomposition.md).

Run `uv run --no-sync python examples/photometric_calibration.py` for
[a two-angle bar search](photometric_calibration.py) with held-out
controls, a masked Gaussian field and conditional bootstrap intervals.
Add `--figure calibration.png` to draw the residuals and detection threshold.
See [calibration](../docs/photometric_calibration.md).
