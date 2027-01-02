# ADR-055 · Interactive observations

Original proposal · FEAT-0066 · Implementation merged · [PR #115](https://github.com/wx-ys/pynbody-extras/pull/115)

Keep a single observation path. Bind vector declarations to the immutable View, retaining the old encoding when absent. Apply the camera basis before sample statistics. Use per-ray directions for radial lenses. Reject unsupported reconstructions. Preserve the scientific weighting and finite support rules of ADR-054. Share geometric neighbourhoods for compatible SPH requests within a slab while retaining field-specific missingness. Keep the existing upstream sampler separate.

Keep viewer state in viz above the calculation and plot packages. Resolve poses into ordinary requests. A preview can change sampling and precision. Only explicit full-resolution observation returns the scientific result to the caller. Store portable settings and explicit source identity, never callbacks, particle buffers or untrusted executable code. A pose change invalidates previous maps, a styling change reuses them. Linked sessions share only requested geometry in a common world frame. Recording seconds are independent of simulation times.

The `gpu` extra remains opt-in under [ADR-105](0105-single-distribution.md). Import wgpu only at the explicit device boundary. Keep NumPy paths usable on headless and CPU-only installations. Device arrays, display colours and depth shading are transient.

Trace threshold surfaces on the measured field. Select the near entry of the first finite segment whose constant value reaches the threshold. Keep missing rays distinct from zero depth and reject unsupported gradients. Shading uses a separate display operation.
