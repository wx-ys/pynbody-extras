# TASK-0037: Compact calculator and result displays and validate bin declarations early

## Context

Notebook examples show repeated identity rows, long lists of defaults and a nested chain printed as a single step. An incomplete bin declaration survives until evaluation.

## Goal

Keep distinguishing settings, frame order and result feedback visible in a compact card. Reject incomplete static axis declarations at construction.

## Actual behavior

The nested steps read `WrapBox -> TransformChain`. Running a bare radial bin raises `nbins is required when edges or lows/highs are not provided.`

## Expected behavior

Fold verbose metadata and parameters. Show ordered leaf steps without changing the executable graph. Keep data-dependent checks at evaluation.

## Reproduction

```python
from pynbodyext.calculate import Bin1D
from pynbodyext.transforms import WrapBox
chain = WrapBox().then(WrapBox().then(WrapBox()))
chain._repr_html_()
Bin1D("r")
```

## Non-goals

No changes to scientific definitions, serialization, recipe identity, execution order or cache policy.

## Acceptance criteria

- [x] Rich cards fold calculator details and parameters. Results, related views and plain text remain informative and escaped where applicable.
- [x] Nested chains list all steps in order, including repeats. Dependency trees retain their structure.
- [x] Missing bin definitions fail immediately. Explicit edges, paired bounds and deferred inputs continue to work.
- [x] Reject mixed definitions, incomplete pairs and invalid static counts without evaluating dynamic inputs. Migrate query-only examples to valid axes.
- [x] Keep saved bins and axis previews short, deterministic and metadata-only. Avoid dumping boundary arrays or accessing measurements.
- [x] Label store reads separately from fresh runs. Flag signatures that cannot reconstruct a calculator. Keep array previews lazy and respect text-only requests.
- [x] For large graphs, decide before building signatures or reports. Bound the default notebook output for repeated references, wide or deep recipes and large recorded runs. Keep status and the first error visible.
- [x] Let readers request a report independently or temporarily select summary or full detail. Preserve ordinary small cards, recipe identity and numerical results.

## Design notes

Use the existing Card blocks and rendering styles. Preserve access to detail through the simple renderer and existing attributes.
Measure both MIME formats together. A shared child can occur many times in a recipe. Defer large reports to Python attribute access so a saved notebook needs no JavaScript or live object registry. Keep Python `repr` stable because the recipe encoder sorts dictionary keys by it.

## Test plan

Reproduce notebook cases, inspect example output, run display, bin, graph and replay tests, followed by repository checks and the full suite.

## Outcome

[PR #178](https://github.com/wx-ys/pynbody-extras/pull/178) implements the notebook and bin changes. Calculator cards show distinguishing inputs and scope. Result cards preview measurements, flag store reads and show errors. The display tests cover repeated steps, escaping, complete diagnostics and indexed particle views. The [bin guide](../../../pynbodyext/calculate/bins/README.md) explains how to update query-only examples.

The [notebook guide](../../../pynbodyext/calculate/README.md#inspect-a-recipe-or-result-in-a-notebook) covers individual report access and `repr_style(..., details=...)`. For a pipeline with 1,000 names sharing one mass sum, the recipe and result produced 26.7 KiB of HTML together in automatic mode and 250.8 KiB in full mode.

## Limits

Automatic mode estimates work from graph metadata. A custom hook may have extra costs. Checking for an uncollected node error can still scan the run. Only the displayed reports are available offline. Explicit full output still embeds folded contents and may be expensive for highly shared recipes.
