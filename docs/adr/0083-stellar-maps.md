# ADR-083 · Project measured stellar kinematic components

[简体中文](0083-stellar-maps.zh-CN.md) · FEAT-0091 · Proposed for review

## Decision

Keep the orbital features and physical membership in [ADR-082](0082-stellar-decomposition.md). Measure one stellar view as an Observation with registered ImageData, optional linear bands, explicit source and detector budgets, and frame and selection metadata. A single-source StellarMaps postprocessor binds that measurement in a calculation graph. An eager view can check a larger parent against the original sample. Use the original target selection, exact ID alignment, formation-clock precision and proposal validation.

Assign each visible point once per detector. Accumulate weighted extensive quantities before dividing. Combine velocity distributions with their within-pixel and between-pixel variances. Estimate support from the pixel weights, merging reflected copies of each contributor. Interpret soft mass as proposed membership, including rejected proposals, and keep absent proposals separate from stars outside the original selection.

Use the existing scene adapter, panel renderer and grid for comparisons. Preserve each panel's own camera and display scale. Orbit axes use an explicit association with stellar IDs. Reuse means, covariance submatrices and physical groups stored with the fit. A figure has no authority to choose an estimator or alter a snapshot.

## Consequences

A named map can be inspected, combined with a saved measurement, replayed or drawn on caller-owned axes. Unknown membership, missing coverage and empty velocity pixels have distinct representations. One column's absence cannot change the denominator for the other columns. A finite aperture, orientation and smoothing width can change an image. Even identical budgets cannot prove that external catalogues contain the same stars.

See the [workflow](../stellar_maps.md), [map tests](../../tests/test_stellar_maps.py) and [layout tests](../../tests/test_stellar_overview.py). Review the observation metadata, scientific conventions and postprocessor interface before integration.
