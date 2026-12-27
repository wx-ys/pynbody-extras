# ADR-074 · Six-dimensional phase-space density and mixing

[简体中文](0074-phase-space.zh-CN.md) · [FEAT-0084](../work/FEAT-0084/en.md)

Proposed for human review. Keep selection and frame handling in existing
providers and keep the numerical routines independent of storage, as in
[ADR-067](0067-framework-boundaries.md).

## Density and resolution

Use physical Cartesian positions and velocities in one declared frame. Use
particle counts to set the smoothing scale and individual masses in the kernel.
An entropy-guided median partition follows the motivation of
[Ascasibar & Binney (2005)](https://arxiv.org/abs/astro-ph/0409233) and
[Sharma & Steinmetz (2006), §2 and Appendix A](https://arxiv.org/abs/astro-ph/0507550).
Split the lower-entropy subspace along its widest coordinate near the count
median. Stop at groups of up to 256 particles by default, or earlier if
ties prevent a balanced split. This retains enough samples to estimate six
variances and their correlations in a typical cell. Shrink its covariance
by 5% towards the two isotropic blocks to limit ill-conditioning. The group
size and shrinkage are smoothing choices. Partition boundaries choose a
metric only. Search the entire source population under that metric.

Compare a regularized local covariance, separate position and velocity
scales, and a fixed global metric. Local changes in scale and the trade-off
between bias and scatter motivate these controls
([Maciejewski et al. 2009](https://arxiv.org/abs/0810.0504)).
The adaptive choice can depend on the orientation of the split planes.
The kernel volume includes the physical Jacobian of the metric.
Use the kth other particle to set the bandwidth on the sample and an
inclusive source list for independent probes. Exclude the kernel boundary
from the sum. The compact quadratic kernel in six dimensions has peak
weight four relative to a uniform ball. Return the effective number of
mass-weighted contributions and mark unresolved support explicitly.

## Histories

Evaluate [Dehnen (2005), equation 41](https://arxiv.org/abs/astro-ph/0504246)
using strict upper tails. Accumulate positive contributions to reduce loss
of precision near the highest densities. Never impose time monotonicity.
Resolution changes, membership, mass loss and star formation all affect the
interpretation. A density estimate does not determine an orbit family.

At low density the volume weight $m_i/f_i$ can be large even for a
low-mass particle. In a local two-epoch check a single particle contributed
nearly half the later volume at zero threshold. Preserve the largest
individual share of each volume tail in the curve and history. This allows
review even after discarding individual estimates. Keep the full integral
and leave the share undefined for empty tails.

Use a property and a single-source postprocessor for one frame. Reuse the
particle trajectory reader for branch order, exact IDs, gaps and pinned
references. Re-estimate each selected population on its own. The default
intersection fixes membership across observed epochs. A reference epoch
can fix tracer weights. Retain each epoch's actual mass separately for
comparison. Growing populations require an explicit membership choice.
Missing observations do not establish a birth, death or dynamical event.

## Acceleration boundary

Rebuilding a tree of all transformed particles for each cell is expensive
for large samples. The optional native search builds one tree on the
globally scaled coordinates, owns the source points and inverse Cholesky
factors, and searches with the metric of each query. For a covariance
with correlation matrix $R$, let $s_i=\sum_j |R_{ij}|$. The matrix
$\mathrm{diag}(s)-R$ is positive semidefinite by diagonal dominance.
This gives a lower bound on the squared distance to a node by summing
squared axis gaps divided by $s_i C_{ii}$. Take the larger of this bound
and the largest of the squared gaps normalized by $C_{ii}$. Prune only if the
bound exceeds the squared distance to the current kth neighbour. Order ties
by source row.

Keep selection, partition policy, units, weighting and recipes in Python.
Compare the search to exhaustive sums and independent transformed trees.
Use detached result arrays and follow [ADR-038](0038-native-array-ownership.md)
for synchronous inputs.
