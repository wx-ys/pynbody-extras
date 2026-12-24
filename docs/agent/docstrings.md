# Scientific API docstrings

[简体中文](docstrings.zh-CN.md) · [Analysis guide](README.md) · [Audit](audit.md) · [Decision](../adr/0059-progressive-disclosure.md)

Use English NumPy-style docstrings. Keep guides and worked workflows in paired English
and Simplified Chinese files. Start with the shortest statement that distinguishes this
operation from its neighbours. An agent may see only that sentence.

## Contract for a public entry

1. **Summary.** One sentence ending in a period. Name the action, physical quantity and
   distinguishing scope or estimator. A result class names the product and its scope.
2. **Extended summary.** State the minimum input, prerequisites and when to choose this
   entry. For particles specify the family, selection, required and conditional fields,
   geometry, centre, orientation, velocity frame and units. Name any mutation, IO, cost
   that affects the choice or optional dependency. Keep decisive caveats above the formula.
3. **Parameters.** Match the effective signature including inherited keyword-only parameters
   such as `source`. Omit `self` and `cls`. Give type, allowed values, default meaning,
   bare-number units, shape, boundaries and which inputs may be calculators. Group names
   only if all meanings and restrictions agree. Separate constructor settings from fields
   read at evaluation. Never copy a second signature into the summary.
4. **Returns** (or **Yields**). Describe type, dimensions in order, units, mapping keys,
   status flags, masks and missing or degenerate results. For a calculator document the
   measured value under `.run(sim).value`, also returned by `calc(sim)`. Distinguish
   a plan, a measured value, a `Result` and a saved reference. Use **Attributes** for
   result records, including optional fields and when each exists.
5. **Raises** and **Warnings** where applicable. Separate invalid requests from a valid
   non-detection. Say when to stop, when a zero has meaning and when a NaN is expected.
6. **See Also.** Name compatible upstream or downstream operations and explain how
   alternatives differ. Use qualified public paths for ambiguous names. A link alone
   gives no guarantee that types, shapes, frames or scientific conventions agree.
7. **Notes.** Give the physical definition or equation, define symbols and sign, units,
   weighting and normalization. Describe the implemented estimator, selection order,
   approximation, numerical safeguards and validity limits. State which uncertainty
   sources are included. Use literal expressions or raw strings for math markup. Link
   longer derivations. Use **References** for attributable methods with a verifiable
   section or equation when available.
8. **Examples.** Include imports and a minimal calculation with an observable check.
   Name preloaded inputs. Test the example with a deterministic fixture or run it
   standalone. Keep advanced composition, replay and performance comparisons in a
   linked guide and executable script. Label illustrative pseudocode explicitly.

Use a heading on its own line followed by hyphens of equal length. Omit inapplicable
sections. Public methods document their own arguments, even when delegating.

## Select by role

| Role | What the reader needs in addition to the summary |
| --- | --- |
| Measurement or numerical function | Parameters when present, returns, conventions, estimator and failure limits in Notes, worked example |
| Plan, Filter or Transform | Order, target and scope, preserved fields, side effects and restoration lifetime |
| Post or postprocessor | Upstream value type, required columns and conditions, output shape, direct use versus a bound plan, offline limits |
| Result, record or configuration | Attributes or constructor options, dimensions, units, validity, lifetime and a read example |
| Pipeline, study or store | Dependency sharing, identity, cache or snapshot semantics, writes and replay restrictions |
| Image or display | Axis order, physical extent, sampling versus display operations, returned object, display dependencies |
| Extension protocol or private helper | Contract and unusual invariants. Keep internal numerical details near their implementation |

## Examples and enforcement

The [FourierModes class](../../pynbodyext/properties/structure/bars.py) separates particle inputs
from configuration. [bar_structure](../../pynbodyext/calculate/bins/_measurements/_bars.py) documents the
detached function. [DehnenResult](../../pynbodyext/properties/bar_pattern_speed.py) shows
how to name optional attributes. [GridProfiles.bar](../../pynbodyext/calculate/bins/profiles.py)
shows an instance method. Their [examples](../../tests/test_bar_docstrings.py) run with an
eight-star fixture and `rings`. The [advanced workflow](bars.md#verify) has a separate sample.

For the ten pilot objects the test checks names against real signatures or annotated fields,
checks sections, and executes every prompt without skips. The [scientific tests](../../tests/test_stellar_bars_example.py)
check numerical meaning. The [package checks](../../tests/test_package_docstring_contracts.py)
also cover every name on the properties index, field descriptions on runtime records
and the summary and Examples of every exported class and routine. For a type
created by the engine, show how to inspect its role through a real consumer.
State when the example expects a preloaded snapshot, result or session.

When editing a curated measurement table, include a bilingual entry and input check in
[topics.json](topics.json). Put the calculation and its limitations in the owning API's
Notes. Give the compatible upstream or downstream operation in See Also. Reuse those
sections in the topic reader. Include the public import, the physical assumptions
and a checked output in Examples. Test preloaded inputs alongside the example under
`tests/test_science_docs_*.py`. Keep [cross-family workflows](workflows.md) self-contained
and identical in both languages. [Topic tests](../../tests/test_topic_disclosure.py)
follow the installed references and run the combinations. Coverage alone cannot
establish scientific validity.

## Discover a new tool from its docstring

Give a public class or function in a non-private module one English summary sentence ending in a period. Use Parameters, Returns (or Yields), See Also, Notes and Examples for inputs, output, composition, definition and a worked `>>>` example. For calculators include simulation requirements, frame, units, weights and degenerate cases. Test the example with a small real input. Write separate Notes and Examples on members that change the estimator, geometry, units or invalid-value policy. Plain execution hooks can share their class workflow.

A public export joins the API catalogue. To join a goal and input matrix, append English JSON to the class or function docstring. In a module without `__all__` this declaration also opts a public name into discovery at its module path. Respect explicit export lists.

```text
Discovery
---------
{"family":"measure/gas/flows","goal":"wind_mass","source":"particles",
 "requires":["mass"],"checks":{"units":"Mass must convert to Msol."},
 "scope":"Use only preselected outflow gas."}
```

Choose an existing `family` or give a new path under an existing subject with `family_title`. Use lowercase identifiers for goal and source. List required fields in `requires`, predicates the field names alone cannot establish in `checks`, and limitations in `scope`. Use `title` for a goal label and both `via` and `how` for a composition. A JSON array can supply several declarations. A separate object such as `{"registration":"registry/derived/my_quantity"}` links the docs to an actual default registration. Perform registration in the implementation. Duplicate routes, conflicts and unknown registrations fail the build. See the [complete calculator test](../../tests/test_disclosure_add_tool.py) and [refresh instructions](disclosure.md).
