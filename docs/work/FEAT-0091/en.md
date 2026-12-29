# FEAT-0091 · Visualization of measured stellar kinematic components

## Context and goal

FEAT-0090 supplies stellar features, physical labels, membership probabilities and IDs. At 4ebce39 the existing 91 stellar tests pass. Component images still require users to rebuild the correspondence between an observation, selected particles and fitted coordinates. This revision is limited to visualizing the existing measurements. Keep the estimators, orbit analysis, particle histories and scientific definitions stable.

## Expected behavior and acceptance criteria

- [x] Render a measured StellarFeatures or StellarComponents directly and bind explicit map recipes to existing calculators. Reuse the observation and scene interfaces. Never fit a model, integrate or recenter a snapshot while drawing.
- [x] Compare the total and selected populations face-on, edge-on and along arbitrary normals. Share scale and grid for like quantities. Give each panel its own camera. Preserve the original labels and show fractions of the full measured mass.
- [x] Keep mass and linear light additive for hard and soft choices, including unclassified and unmeasured rows. Check detector limits, wider selections, masks and ID order.
- [x] Support velocity moments, ages, abundance, light, colours and reliable masking at low effective counts. Keep measurement units separate from the display transform.
- [x] Link pairwise orbital coordinates and the measured distributions. Reuse fitted means, projected covariances and component identities. Support independent frequency inputs with exact ID alignment.
- [x] Provide a runnable example, paired guides, quantitative controls and a separate PR. Verify on real snapshots locally. Keep private data outside version control.

## Result and review

Use [the map guide](../../stellar_maps.md) and [example](../../../examples/stellar_maps.py) to reproduce the overview from one result. A projected Observation retains the source and detector budgets. The PanelGrid retains per-panel cameras and the original measurement units. The [benchmark](../../../benchmarks/compare/stellar_maps.py) separates drawing from the fit.

Review the detector conventions, treatment of rejected assignments and plan replay in [ADR-083](../../adr/0083-stellar-maps.md) and [PR #180](https://github.com/wx-ys/pynbody-extras/pull/180).
