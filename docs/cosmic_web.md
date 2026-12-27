# Cosmic web classification and tidal anisotropy

[简体中文](cosmic_web.zh-CN.md) · [Measurement index](../pynbodyext/properties/README.md) · [Runnable example](../examples/cosmic_web.py)

Use **T-web** for the local gravitational environment, **V-web** for compression
of the peculiar velocity field and **tidal anisotropy** for a continuous measure
of the differences between tidal eigenvalues.

## Start with a complete volume

Both Fourier transforms require the entire periodic parent box on a uniform
Cartesian grid. Supply `periodic=True` in the grid and `full_box_size` from
independent simulation metadata. The latter is one physical length or three
in **xyz order**, even if the bins are ordered differently. Each grid axis
must span the corresponding side and have at least two cells.

A periodic deposit wraps coordinates into its own edges. It cannot tell whether
a catalogue, particle selection or file includes the whole volume. Check the
boundary conditions, shard counts and material content before setting up the
measurement. For a zoom simulation include the coarse exterior. Exclude
massless tracers and avoid double counting winds or compact objects. A galaxy
cutout or the refined region alone is unsuitable. Sample a precomputed parent
field at galaxy positions instead. A regional `read_product` crop loses its
periodic flag and is rejected.

All lengths below are physical kpc. For a Gaussian radius of 2 comoving Mpc/h,
use `2000 * a / h` kpc at scale factor `a`. Use peculiar velocities in km/s
with the Hubble expansion removed. The normalization `hubble` is H₀ in
km/s/Mpc, so `100 * h` is appropriate for dimensionless `h`. Unit-bearing
inputs can use equivalent units.

## Share one particle deposit

Run `uv run --no-sync python examples/cosmic_web.py` for a self-contained
periodic example with analytically matched tensors. For an already loaded
complete snapshot `sim` whose physical origin is zero, supply its box side
`L` in kpc and its `a` and `h` as above.

```python
import numpy as np
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.properties import ParticleDeposit, TidalAnisotropy, TWeb, VWeb

x, y, z = [Bin1D(axis, 0, L, 64, units="kpc") for axis in "xyz"]
flow = ParticleDeposit(x @ y @ z, "vel", method="cic", weight_field="mass", periodic=True)
radius = 2000 * a / h
tide = TWeb(source=flow, field="weight", full_box_size=L, smoothing=radius,
            threshold=0.2, return_eigenvectors=True)
shear = VWeb(source=flow, full_box_size=L, smoothing=radius, threshold=0.4, hubble=100*h)
plan = Pipeline({"t": tide, "v": shear, "a": TidalAnisotropy(source=tide)})

key = plan.signature_key
out = CalculatorBase.from_key(key)(sim)
fractions = np.bincount(out["t"]["web_type"].ravel(), minlength=4) / out["t"]["web_type"].size
```

The velocity deposit supplies both a mass denominator (`weight`) and a
mass-weighted mean vector (`values`). Equal-volume cells give the same density
contrast from cell mass or mass per volume. T-web alone can use
`ParticleDeposit(x @ y @ z, periodic=True)` with the default `field="density"`.
A dimensionless input represents the nonnegative density ratio ρ/⟨ρ⟩.
Add one to a signed contrast before passing it to T-web.
V-web smooths **cell means after deposition**. Particle weighting is part of
the upstream recipe. An empty mean is undefined. Coarsen the grid until all
cells have support. Replacing missing velocities with zero creates artificial shear.
The Gaussian is applied on top of the deposition window. Check convergence
in cell size and smoothing radius before interpreting fine structure.

The portable recipe includes the parent box, smoothing radius, threshold,
field, output flags, velocity normalization and upstream plan. Keep the recipe
and input identity with the result. A scalar grid file alone omits part of
this information. Linear bins expressed by endpoints and a count keep the
recipe compact even for fine meshes.

## Analyze a measured grid

For a detached density or velocity deposit use `t_web` or `v_web` with the same
keyword settings. This example reuses one measured mapping from the previous plan.

```python
from pynbodyext.properties import t_web, tidal_anisotropy, v_web

grid = flow(sim)
t = t_web(grid, field="weight", full_box_size=L, smoothing=radius, threshold=0.2)
v = v_web(grid, full_box_size=L, smoothing=radius, threshold=0.4, hubble=100*h)
alpha = tidal_anisotropy(t)["alpha"]
labels_at_01 = (v["eigenvalues"] > 0.1).sum(axis=-1)
```

A threshold scan can reuse the eigenvalues. A new smoothing scale requires a
new field measurement. Always report the two settings together with the
assignment scheme, weighting, grid and redshift. The example thresholds are
illustrative. Smoothing can reduce even the largest positive eigenvalue below
a chosen threshold.

## Interpret the fields

For density contrast δ = ρ/⟨ρ⟩ − 1, the normalized Poisson equation is
∇²φ = δ. T-web applies the multiplier kᵢkⱼ/k² to the contrast in Fourier
space, setting the uniform mode to zero. The Hessian trace gives the smoothed
contrast. With zero smoothing the known contrast supplies the last diagonal
through the trace identity. V-web uses −(∂ᵢvⱼ + ∂ⱼvᵢ)/(2 H₀). Its trace
is the negative smoothed velocity divergence in Hubble units. Both use
exp(−k²R²/2) with Gaussian standard deviation R. The unobservable sign of
each Nyquist frequency cancels odd powers, while its square survives.

Grid dimensions follow the incoming bins. Tensor components always use xyz.
Eigenvalues are dimensionless and descending. Magnitudes up to 16 float64
epsilons times the largest absolute eigenvalue on the grid are set to zero
to suppress spurious compression in null directions. The count **strictly
above** threshold gives `web_type`.

| Code | Environment | Directions above threshold |
| --- | --- | --- |
| 0 | Void | None |
| 1 | Sheet | First |
| 2 | Filament | First and second |
| 3 | Knot | All three |

`TidalAnisotropy` shares the T-web result. Its `delta` is the sum of the three
eigenvalues. Its `q2` is half the sum of the three squared pairwise differences.
The ratio `alpha = sqrt(q2) / (1 + delta)` is independent of the threshold.
Nonpositive or numerically unresolved denominators give NaN. The detached
function also accepts individual dimensionless **tidal** eigenvalue triples.
Velocity shear has a different trace and cannot supply this density normalization.
A single R measures a fixed-scale environment. For a halo-dependent scale such
as a spherical top-hat radius of four times `R200b`, the low-k matching in
[Paranjape et al., Appendix A2](https://arxiv.org/abs/1706.09906) gives a
Gaussian standard deviation of approximately `4 * R200b / sqrt(5)`. Here the reference
density is the cosmic mean matter density. Evaluate the tensor at a series of
resolved radii and interpolate its components to the desired radius before
diagonalizing. Verify convergence with respect to this spacing.

## Sample a filament axis

Use the containing cell for class codes and eigenvectors. For a filament
with a distinct smallest eigenvalue, the third column gives the least
compressed axis. Compare it to a nonzero spin in the same Cartesian frame.
The absolute cosine removes the arbitrary sign.

```python
from pynbodyext.properties import sample_grid

# points has shape (N, 3) in bin order, spins has shape (N, 3) in xyz order.
labels = sample_grid(out["t"], points, "web_type", method="ngp")
basis = sample_grid(out["t"], points, "eigenvectors", method="ngp")
axis = np.asarray(basis)[..., :, 2]
norm = np.linalg.norm(spins, axis=-1)
valid = (labels == 2) & (norm > 0)
alignment = np.abs((axis[valid] * spins[valid]).sum(-1)) / norm[valid]
```

Check the gap between the last two eigenvalues against your uncertainties.
Near degeneracy the axis is poorly constrained. For continuous positions
interpolate `tensor` with `return_tensor=True` and diagonalize the sampled
matrix before classifying. Interpolating class codes or signed eigenvectors
can produce meaningless results.

The global FFT needs the whole grid in memory. The default path keeps six
independent tensor components during the solve and diagonalizes in blocks.
Each optional matrix field adds nine float64 numbers per cell to the output.

## Methods and applications

- [Forero-Romero et al. (2009)](https://doi.org/10.1111/j.1365-2966.2009.14885.x) derive the normalized potential in Appendix A.
- [Hoffman et al. (2012)](https://doi.org/10.1111/j.1365-2966.2012.21553.x) define the velocity shear in equation 4.
- [Paranjape, Hahn & Sheth (2018)](https://arxiv.org/abs/1706.09906) define q² and α in equations 9 and 10 and discuss smoothing near haloes.
- Martizzi et al. apply the classification to [gas environments](https://arxiv.org/abs/1810.01883) and [galaxy formation](https://arxiv.org/abs/1907.04333).
