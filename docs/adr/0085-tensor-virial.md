# ADR-085 · Tensor virial measurements in physical coordinates

[简体中文](0085-tensor-virial.zh-CN.md) · FEAT-0093 · Proposed for review

## Decision

Keep the existing particle property, one-input postprocessor and detached timeline contracts. Share source selection, exclusion, softening, gravity and error sampling with [torque](0075-angular-momentum.md). Stream one force field at a time when measuring live particles. Retain only moments and diagnostics by default. Retain IDs and individual masses on request. Reuse measured accelerations when torque and virial analyses share a graph. The torque vector alone loses the symmetric force moment. Neither orbital binding energy nor classical rotational inertia can replace a term.

Use physical xyz components with velocities equal to derivatives of physical positions. Converting comoving length units does not add Hubble flow. The default subtracts target mass means of position, velocity and each acceleration, keeping the axes parallel to the input axes. This removes a uniform field even if a large bulk term would otherwise dominate roundoff. A declared accelerated observer subtracts the observer acceleration once. A spinning observer uses the derivative in that frame, including the Coriolis, centrifugal and Euler accelerations. A fixed basis rotation just changes components. Compare epochs with one inertial orientation and no unresolved image seam.

For sym(A) = (A + Aᵀ)/2, differentiate I = Σm rrᵀ at constant individual masses. Then İ = 2 sym Σm rvᵀ and ½ Ï = 2K + Σ Wₛ + observer terms with K = ½ Σm vvᵀ and Wₛ = sym Σm raₛᵀ. Normalize by the sum of Frobenius norms of the contributing tensors. An absent scale gives NaN. Degenerate eigenspaces do not identify individual axes. A trace can hide large terms of opposite signs. An observer change or a rotating figure can produce large component derivatives with constant trace.

## What observations constrain

[Parker (1954)](https://doi.org/10.1103/PhysRev.96.1686) gives the particle tensor equations and their scalar contraction. [Lebovitz (1961)](https://articles.adsabs.harvard.edu/pdf/1961ApJ...134..500L) develops rotating fluid virials. We compute the instantaneous symmetric force moment and keep the accelerations of the observer explicit, allowing a time-dependent angular velocity. [Ballesteros-Paredes et al. (2009)](https://arxiv.org/abs/0811.3234) separate the external contribution from self-gravity. We retain its sign and directions. A uniform acceleration cancels in the mass frame, whereas its spatial variation can compress one axis and stretch another.

- [Binney (2005), §2](https://arxiv.org/abs/astro-ph/0504387) connects ordered and random motion to shape. [Agnello & Evans (2012)](https://arxiv.org/abs/1201.4345) illustrate the distinct roles of tracer and gravitating populations. We measure the full second velocity moment. No projected dispersion or symmetry assumption enters it.
- [Blum (1995)](https://arxiv.org/abs/astro-ph/9503046) motivates the rotating bar control. Transport of new members through an aperture, mass evolution and a rotating basis can all change a sampled I. Check identity and the observer before differencing. Use explicit physical times, local estimates and convergence tests. A cadence contrast measures sensitivity and cannot bound unresolved time structure.
- [Davis et al. (2011)](https://arxiv.org/abs/1007.4196) test the effect of halo surface pressure. [Krumholz et al.](https://arxiv.org/abs/2501.16474) compare nested apertures and [Chevalier et al.](https://arxiv.org/abs/2606.08494) explore physically selected structures. Vary receiver aperture and source extent independently. Membership changes alone give no measured transport rate.
- [Ganguly et al. (2024)](https://doi.org/10.1093/mnras/stae032) and [Lee et al.](https://arxiv.org/abs/2507.03788) motivate signed, directional environmental terms. A linear acceleration gradient T gives W = sym(I Tᵀ) about the mass centre. Directly accumulate sampled forces to include nonlinear tides. A virial tensor has units of energy and a tidal gradient has units of inverse time squared. Potential fits do not establish independence from other mass components.

## Control volume

[Chandrasekhar (1960)](https://doi.org/10.1016/0022-247X%2860%2990025-1) shows why the tensor magnetic term matters even for a static configuration. In our convention the trace of the magnetic volume term is the integrated magnetic energy. Along a uniform field the term is negative. Perpendicular to the field it is positive. Its surface counterpart matters in a finite domain.

Use the Eulerian momentum equation in a fixed physical region. [McKee & Zweibel (1992)](https://doi.org/10.1086/171946), [Dib et al. (2007), equations 1–2](https://arxiv.org/abs/astro-ph/0607362) and [Weis et al. (2024)](https://doi.org/10.1093/mnras/stae1518) motivate independent surface, volume and time terms. With outward normal n, define stress σ = −P Id + (BBᵀ − B² Id/2)/(4π) in Gaussian units and Φ = ∮ρ rrᵀ (v·n) dA. The first derivative loses Φ. To the particle right hand side add

    −∫σ dV + sym ∮r(σn)ᵀ dA − sym ∮ρ rvᵀ (v·n) dA − ½ dΦ/dt.

This follows by integrating the momentum divergence by parts. Uniform pressure and magnetic stresses each cancel on a closed boundary. A uniform stream cancels the bulk kinetic term. Fixed triangles and cell quadrature estimate these integrals. Coverage cannot certify agreement with numerical face fluxes. Changes of boundary, mass sources, unresolved velocity correlations and additional forces require independent evidence. Never sum total hydrodynamic accelerations with the stress estimate. Retain partial terms with reasons when fields or adjacent outputs are unavailable.

## Consequences

No new solver, file format, dependency or calculator node kind is needed. The old gravity and torque recipes keep their physical meanings. Private data stay outside version control. Sufficient sampling, disjoint gravitating matter, complete dynamics and a meaningful observer remain scientific responsibilities. A numerical comparison alone cannot establish equilibrium, stability or binding.
