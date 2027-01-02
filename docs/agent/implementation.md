# Extending an API by role

[Analysis guide](README.md) · [Scientific docstrings](docstrings.md)

Use the section matching the API's role. Check the existing inputs, units and examples before adding an operation.

## measurement

For a new particle measurement, follow `ParamSum` in `pynbodyext.properties` and implement
`calculate(self, sim, params=None)` on a `@PropertyBase.dataclass` subclass. Declare dynamic
inputs with `Param` and read their resolved values from `params`. Test the selected view,
physical unit conversions and an empty selection against a small reference calculation.

## postprocessor

Use `@PostprocessorBase.dataclass` and implement only the science hook `process(self, value)`.
The inherited keyword-only `source` takes one calculator and passes its public value through
with units unchanged. Keep other settings static and bundle multiple inputs in a named
`Pipeline`. For a fixed mapping, declare `required_inputs` on the postprocessor.
The graph checks the exact names at binding and the availability of each value before
calling `process`. See `SurfaceVolumeFlux` and `SurfaceMassFlux` for two different
physical outputs that share geometry. Use `run` to inspect collected failures.

## post

Follow `PPVSpectrum` for a reusable `Post` with `process(self, value)` and static settings
on a frozen dataclass. Compare `op.apply(measured_value)` with `op(source_calculator)(sim)`.
Replay requires the defining module to register the same operation ID and version.

## filter

Implement `FilterBase.calculate` with one Boolean per particle in the active view.
Combine predicates with `&`, `|` and `~`, then pass the expression to `calc.filter(...)`.
Only intersections preserve an unambiguous `FamilyFilter` constraint, so check the
resulting view as well as the mask in [selection tests](../../tests/test_selection_observations.py).

## transform

Follow `ShiftPosTo` and return a reversible handle from `build_handle(sim, target, params)`.
Apply the change to `target`, which may differ from the view used to resolve parameters.
Test restoration on success and failure in [pipeline scope tests](../../tests/test_pipeline_branch_scopes.py).
An explicit `RevertPolicy.NEVER` leaves the mutation in place.

## function

For a calculation on saved arrays, put the numerical work in an independently testable
function such as `ppv_spectrum`. Verify axis order, units and boundary cases directly.
If a graph also needs the operation, delegate to the same function from a `Post`.

## method

Check the receiver and the defining class before extending an inherited method.
For calculator calls, `calc.run(sim)` returns a `Result` while `calc(sim)` returns the public
value by default. Exercise the public receiver in [calculator contract tests](../../tests/test_calculate_contract.py).

## property

Read a property on its owning object without parentheses. For example, `Field2D.image`
adapts bin order `(nx, ny)` to image order `(ny, nx)` and retains pixel boundaries.
Test a non-square grid and a known pixel before changing this adapter.

## record

Use the producer's output to check field order, missing values and provenance.
For example, `first_infall` returns records whose `outer` and `inner` each hold a
`FirstCrossing`. Test incomplete endpoints and saved references in
[assembly tests](../../tests/test_assembly.py) before changing the record layout.

## result

Inspect `Result` for execution status and use `.value` for the scientific product.
For a `DehnenResult`, check `detected` and `reason` before reading `pattern_speed`.
When extending stored products, test that field names, units and optional diagnostics
survive a `ValueCodec` round trip as in [the bar tests](../../tests/test_dehnen.py).

## interface

Implement the hooks required by the consumer. For example, a `CardRenderer` supplies
`card(card)` and escapes user text when producing HTML. Exercise the implementation
through a real card in [display tests](../../tests/test_display_styles.py).

## class

Check how the class is constructed and which data it retains. For example,
`grid.select("count", "mass.sum")` creates a `SavedBins` without particle membership.
Inspect `keys()` before adding a downstream operation and request missing fields
on the live grid before detaching it.

## enum

Use the declared members at the receiving API, for example `RunOptions(errors=ErrorPolicy.COLLECT)`.
Check node failures before using collected results. When adding a policy, exercise
its serialized value and runtime behaviour in [execution tests](../../tests/test_calculate_runtime.py).

## exception

Catch the most specific failure that the caller can address. For `CycleError`, trace
both explicit dependencies and calculator-valued parameters back to the repeated node.
Test the failing graph and a corrected version with the cycle removed.

## configuration

Pass execution settings through `RunOptions`, for example `calc.run(sim, options=RunOptions(observe=False))`.
Keep parameters that change the scientific estimate in the calculator recipe.
Check new run options against the accepted overrides in [calculator contract tests](../../tests/test_calculate_contract.py).

## calculator

Compose existing calculators first, for example `x @ y` for two `Bin1D` axes in storage order.
For a new node kind, check signature encoding, reconstruction and rendering in the
[calculator contracts](../../pynbodyext/calculate/REFERENCE.md). Verify that the rebuilt
recipe gives the same result in [signature tests](../../tests/test_signature_roundtrip.py).

## pipeline

Build `Pipeline` from an ordered mapping of names to calculators and reuse shared dependencies.
Bind a common transform to the pipeline and keep output-specific changes on their branches.
In [scope tests](../../tests/test_pipeline_branch_scopes.py), reverse the output order and
check that a failed restoration stops later branches even under `collect_partial`.
