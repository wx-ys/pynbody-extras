# ADR-082 · Particle identity and stellar kinematic decomposition

[简体中文](0082-stellar-decomposition.zh-CN.md) · FEAT-0090 · Proposed for review

## Decision

A stellar label depends on the chosen galaxy, potential, rest frame, reference pole, stellar sample and model. Registering a global derived field would hide those choices and permit competing classifications to overwrite one another. Use the existing property, postprocessor and filter extension points. Keep a detached measurement with durable integer IDs. Offer a detached array aligned to a requested view and a family-aware filter to feed the existing scientific measurements. The caller can save two competing model fits without mutating the snapshot.

Fit gravity on the complete active mass view before choosing the stellar targets. Guard against obvious omissions of nonstellar mass. A precomputed model is a deliberate trust boundary. Its owner supplies the origin, boundary convention and mass accounting. Record the centred coordinates and fitted field to support independent orbit checks. Use the unique stable branch in the azimuthally averaged field for equal-energy circularity. Keep a separate local speed diagnostic and leave failed solutions unresolved.

Keep likelihoods, model selection, Gaussian responsibilities, physical group probabilities, randomized assignments and confidence rejection distinct. Use the same membership contract for independent postprocessors. No estimator establishes orbital trapping. A weak net spin has no automatic sign even when the second moment of the poles is strongly concentrated.

## Consequences

A saved result includes the input features and field. This costs storage proportional to the number of stars and probability columns. An explicit sampling limit reduces mixture fit time while retaining full membership outputs. Record the fitted IDs in that case. Selection by ID is valid only within the same stellar ID namespace. Arbitrary arrays supplied in measurement order need a new recipe after a row-order change.

Reuse branch study receipts and clock validation. Track physical names separately from a statistical overlap assignment. Preserve endpoint masses, missing observations, formation evidence and cadence breaks. A changed label under a fixed classifier remains a candidate. Confirming transport requires independent evidence. Changes to orbital coordinates, normalization, masks or classification conventions require a new measurement and scientific review before comparing to pinned results.

See the [scientific guide](../stellar_decomposition.md), [history tests](../../tests/test_stellar_history.py) and [reproducible comparison](../../benchmarks/compare/stellar_decomposition.py).
