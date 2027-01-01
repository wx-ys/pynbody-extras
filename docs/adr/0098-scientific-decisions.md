# ADR-098 · Scientific decisions under equivalent inputs

[简体中文](0098-scientific-decisions.zh-CN.md) · BUG-0034 · 2027-01-02

## Decision for review

Execution choices must preserve the scientific sample and its interpretation. Check particle identities, units, support and method metadata before comparing final numbers. This decision uses the existing model, history, projection and result boundaries. The engine remains independent of these methods.

### Dynamics

Compilation retains the source field's checked coefficients, symmetry, singularities and adaptive fit decision. The orbital envelope check covers the initial point, completed fixed steps, accepted adaptive endpoints and recorded dense outputs. It does not bound the continuous path between samples. A failed fit or an excursion remains visible to classification even after downsampling. A genuinely external callable still requires declared symmetry.

### Histories and budgets

Compare formation dates to the same ordered observed epochs. A later reappearance cannot give a known star a new birth. Distinct time and scale-factor measurements can be compared by the intervals they imply, without assuming a cosmology between snapshots. Treat ambiguous birth membership as an input error. A gas particle's metal mass is a subset of its mass. Validate it before grouping.

### Ordering and ties

Use a stable reduction for each group. A formation milestone is the first recorded time reaching its requested mass fraction. An absorption percentile is a linear interpolation inside a nonempty channel. On a plateau use its first endpoint. Use the supplied spectral coordinate to accumulate areas before projecting the quantile to a velocity. Signed ray integration must retain small residuals through backend retries.

### Compatibility

Keep scientific metadata separate from fitted parameter columns. Refuse conflicting flattened keys and preserve access to the structured result. Advance affected recipe versions so a fresh call cannot select an old current value. Immutable pins remain historical measurements. Recompute from the original inputs to adopt changed methods.

## Method versions and impact

| Recipe | Old | New | Recompute when |
|---|---|---|---|
| `OrbitIntegration` | 0 | 1 | A track in an adaptive field was saved sparsely. A missed excursion can suppress a dynamical label. |
| `ParticleSample` | 0 | 1 | A scalar from a float32 column is compared at an epoch boundary after conversion. Retain the conversion factor per field and snapshot. |
| `StellarKinematics`, `StellarMaps` | 0 | 1 | Physical formation dates are at an epoch boundary. Ages or birth budgets can change. |
| `StarFormationHistory` | 2 | 3 | Equal birth times or close mass fractions affect a formation milestone. |
| `RadialTransport` | 2 | 3 | Check absolute metal masses before interpreting a flux. |
| `PlanarTransport` | 1 | 2 | The same per-particle budget applies on both sides of the plane. |
| `ParticleClumps` | 1 | 2 | Group mass was rounded near a cut. |
| `ClumpCatalogue`, `GridClumpCatalogue` | 0 | 1 | A mass threshold or missing hierarchy value can change selection. |
| `SightlineAbsorption` | 0 | 1 | A cumulative percentile lands on a flat part of the spectrum. |
| `GridRay`, `OffAxisProjection` | 1 | 2 | Large signed chord contributions nearly cancel. |
| `ObservationPlan`, `RenderPlan` | 0 | 1 | A Cartesian view contains such an integral or mean. |

Use the effective source version in composed recipes. A saved track cannot reveal missing intermediate steps. Integrate from the initial conditions to obtain the new coverage decision. This change does not rewrite archived tracks or reclassify a previously pinned result.

For absolute metal masses, allow a relative error of four double-precision machine epsilons for conversion roundoff and cap that residual at the parent mass. There is no absolute tolerance at zero. For photometry the fit is unchanged. Only the ambiguous flat export fails. The compensated projection addresses cancellation of representable products. It cannot recover precision lost in the input or represent an out-of-range product.
