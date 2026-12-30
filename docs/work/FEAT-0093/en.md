# FEAT-0093 · Tensor virial analysis and multicomponent dynamical balance

## Goal and baseline

Use the tensor equation to quantify anisotropic support, time variation and external forces in galaxies, bars, haloes and gas. At main 4ebce39a, `python scripts/locate.py TensorVirial` finds no source. InertiaTensor measures rotational inertia. SelfBinding uses pair potential energy. Neither gives the required second mass moment or force moment. GravitationalTorque already solves the necessary fields and stores velocity only with tracking.

## Requirements and acceptance

- [x] Share the gravity selection, source solves and accuracy checks. Provide a snapshot measurement and a reduction of detached torque measurements. Require actual velocity. Keep exact optional IDs, physical units, target coverage, solver metadata, smooth-source assumptions and disjoint particle sources. Verify filters, arbitrary groups, external potentials, translations, boosts, rotations, degeneracies and invalid inputs.
- [x] For adaptive potentials introduced during integration, preserve fit decisions and count the selected receivers and their mass inside each sampled envelope. Check replay and compare the linear tide with the measured force moment.
- [x] Measure I, its first derivative, K, signed symmetric W by source, their sum and the full tensor balance. Provide traces, principal values and directions and a scale-free residual with an undefined zero scale. Separate inertial, centre-of-mass, accelerating and rotating observers. Check uniform acceleration, linear tides, a Newtonian and a softened pair, source truncation and a rotating bar.
- [x] Follow fixed IDs of constant individual mass using physical times and common inertial components. Keep missing measurements, receipts, changing membership and mass changes separate. Compare local derivatives of I on unequal steps with the instantaneous equations, report numerical error indicators, and refuse invalid comparisons. Exercise particle samples, shared bins, Pipeline, Study and portable replay.
- [x] Treat fixed physical control volumes separately. Account for thermal and magnetic stress in the volume and on the surface, advected momentum, the derivative of the inertia flux, gravity and independent body forces. Reuse field sampling and mesh conventions. Mark incomplete terms and coverage, enforce consistent boundaries and avoid charging pressure twice. Check uniform and nonuniform analytic fields, time variation, incomplete surfaces and inadequate sampling.
- [x] Measure performance and sensitivity to selection, source extent and resolution on reproducible and locally available inputs. Deliver paired guides, decision, runnable examples, acceptance and regression tests, generated indexes, handoff and a separate PR for review.

## Design and limits

Start with collisionless particles. Follow the existing measurement, analysis and numerical layers. Use native pynbody arrays and units, blocked NumPy reductions and existing solvers. Keep raw simulations and individual private results local. No new reader, storage layer or native solver. Physical velocity conventions, independent external mass, unresolved stresses and force completeness require evidence. A small trace alone cannot establish equilibrium or binding.

## Verification plan

Run focused analytic tests first, then the owning integration checks, equivalent commands for make check and make test-all, disclosure and retention checks. Compare independent particle sums, convergence under cadence and spatial refinement, and results restored from a fresh process. Leave integration to review.

## Result and review

[PR #187](https://github.com/wx-ys/pynbody-extras/pull/187) is open for scientific and interface review. See the [decision](../../adr/0092-tensor-virial.md), [guide](../../tensor_virial.md), [example](../../../examples/tensor_virial.py) and [benchmark](../../../benchmarks/compare/tensor_virial.py).

The rotating figure has constant trace and changing tensor components. On two local simulations, changing the source radius affected the fixed dark matter cohort and the aperture-selected stars differently. Stellar mass changes prevented a constant-mass comparison. A small error in a force moment could coexist with a failed tangential force test. The gas volumes lacked evidence for feedback and mass source terms. Retain the partial budgets and the area fractions. Individual measurements and simulation data remain local.
