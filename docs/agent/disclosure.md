# Query the installed analysis catalogue

[简体中文](disclosure.zh-CN.md) · [Five worked actions](actions.md) · [Scientific API contract](docstrings.md) · [ADR-060](../adr/0060-packaged-disclosure.md)

Use `pynbodyext.disclose` from an installed core package. A caller needs neither a repository nor a snapshot to browse. The external agent chooses the estimator and decides which code to write or run. The function returns JSON-compatible data. It never runs examples or assesses a live dataset.

## Choose one action

```python
from pynbodyext import disclose

root = disclose()
actions = root["children"]
options = disclose("measure")
topics = disclose("measure/dynamics")
hits = disclose(query="stellar bar", limit=3)
```

Start with `measure`. If the definition is ambiguous or data are missing, clarify them. Use `advance_when` to decide whether to follow `next`. Stop as soon as a step satisfies the requirement.

| Path | Question to resolve |
| --- | --- |
| `measure` | Does a dedicated measurement match the physical definition, frame and available fields? |
| `compose` | Can a pipeline of existing filters, transforms, measurements and measured values produce it? |
| `derive` | Can a registered bin field or a postprocessor on an existing value supply the missing transformation? |
| `calculator` | Is direct particle access necessary to implement the definition? |
| `native` | Does profiling identify a kernel preventing a correct implementation from meeting a specific performance target? |

Read `disclose("derive", section="Example")["content"]` to inspect one worked step. Each action has an independently tested example on the same stellar disc. The order above describes implementation choices. The levels in [ADR-059](../adr/0059-progressive-disclosure.md) describe how much detail to read at each choice.

## Find measurements without knowing names

Use a short scientific phrase and the available data type. For example, look for
a velocity spectrum on a periodic grid.

```python
from pynbodyext import disclose

page = disclose(query="periodic velocity spectrum", routes=True, limit=3)
options = page["children"]
for option in options:
    print(option["path"], option["title"], option["requires"])
```

Compare the candidates. For one path, `disclose(path)` returns the final signature,
scope, checks and upstream steps. Check `details.requires` against available fields
**and** settings, including supplied radii or bin edges. Use `fields` and `checks` on
this overview only. Request `disclose(path, section="Output")` separately for the
return contract. API paths accept the same short headings where available.
For example, `Output` links to `Returns` or `Yields`. The response identifies
the original `source_section`. An API's `Inputs` describes its parameters.
On a route, `Inputs` covers the starting data for the entire workflow.

Use exact `goal` and `source` identifiers from a matrix. A pair without a path
opens the unique matching route. For multiple matches, select one of the
returned paths before supplying evidence. For repeatable workflows keep
the explicit path, since new routes may share existing identifiers.

`routes=True` searches the English and Chinese route labels, input names, API
summaries and constraints. It ranks words and adjacent Han character pairs,
giving more weight to specific terms and titles. This lexical search cannot
interpret negation, verify units or guarantee coverage of synonyms. Prefer
short terms over whole questions. Scope the search with a subject path or
continue with `next_offset`. If the list is empty or unsuitable, browse the
matrix or try ordinary `query` for APIs and guides before inferring a gap.

## Follow a measurement from inputs to science

```python
from pynbodyext import disclose

goals = disclose("measure/bars")["children"]
sources = disclose("measure/bars/window")["children"]
route = disclose(sources[0]["path"])
requirements = route["details"]
entry = requirements["entry"]
overview = disclose(entry)
notes = disclose(entry, section="Notes")["content"]
```

A windowed estimate needs stars with position, mass and velocity. Verify the centred face-on selection, rest frame and consistent units. Check `detected`, `reason` and the finite rate. A saved profile can yield a different peak-ring estimate. Inspect `measure/bars/peak/profile` and `registry/posts/profile.bar` for its constraints. The alternatives are distinct estimators. A route describes required evidence. It cannot confirm that the input satisfies it.

## Browse a scientific subject

Choose a child of `measure`. The seven subjects use the same lookup pattern.
Request a [worked combination](workflows.md) on the subject or follow one
of its measurement families to a more specific operation.

```python
from pynbodyext import disclose

task = "measure/gas/flows"
route = disclose(task, lang="zh-CN")
entry = route["details"]["entry"]
formula = disclose(task, section="Definition")["content"]
example = disclose(task, section="Example")["content"]
workflow = disclose("measure/gas", section="Workflow", lang="zh-CN")["content"]
```

Here the selected calculator is `pynbodyext.properties.RadialMassFlux`. Check
`requires` and `check` in `details` before inspecting its call signature with
`disclose(entry)`. Compare other children if the task calls for phase-separated
transport. Each [family record](topics.json) gives a starting point. Follow
`disclose(route["matrix"])` for the [goal and input choices](matrices.md).
For instance, `disclose(task, goal="shell_flux", source="particles")` gives
the required inputs and checks for one shell. The original `measure/bars`
paths remain shared by the corresponding dynamics branches.

| Family section | Source on the selected API |
| --- | --- |
| `Inputs` | `Parameters` for the constructor or call. Check the required particle fields separately in `details` and `Definition`. |
| `Definition` | `Notes` on definitions, algorithms and validity limits |
| `Output` | `Returns` on the measured value |
| `Composition` | `See Also` on compatible operations |
| `Example` | `Examples` with the expected result and any preloaded inputs |

Linked sections report the original `entry` and `source_section`. The topic overview
and workflows are bilingual. These API sections return `lang="en"`. The same
links appear on preparation, pipeline, binning, observation and replay under
`compose`. On `derive`, `calculator` and `native` use `Worked example` to read
the linked API example alongside the action's existing `Example`.

## Read only the requested detail

For composition, explore `compose/prepare`, `compose/pipeline`, `compose/bins`, `compose/observe` or `compose/replay`. Class summaries keep methods in a separate child. Expand that child to see the available members, including inherited ones.

- Follow `children` and `references` using the returned IDs as `path`. An ID resembling a file name is a catalogue key. The reader never opens it as a path. Root references lead to `api`, `registry`, `guides` and `examples`. The `api` tree includes the whole audit. Prefer a documented public export. A private definition, candidate or unlisted name in the inventory carries no public guarantee.
- Use `query` for a case-insensitive substring of a name, topic, keyword or summary. Inside a branch, it searches descendants. Check the qualified path before choosing among collisions. Use a known public name directly, e.g. `disclose("pynbodyext.properties.FourierModes.run")`. Explicit `api/` keys identify source definitions, including same-named modules. Read `Aliases` when present for import paths and method owners.
- An API overview includes its summary, signature, documentation status and available sections. `?` means an unavailable signature. Symbolic defaults describe omitted arguments. Only request headings that are present, e.g. `Description` for prerequisites, `Parameters`, `Returns`, `Notes` for formulae and algorithms, or `Examples`. For a full script, read `disclose("examples/stellar_bars.py", section="Source")`. Read the first guide section for setup shared by later sections.
- `lang="zh-CN"` selects Chinese where authored. Inspect the returned `lang` for fallback, and use the exact section names in that language. API docstrings are English. Use `offset=next_offset` to continue a list and `start=next_start` to continue the same section until the corresponding key disappears. Default pages contain up to 12 entries or 4,000 characters. Limits count characters, not model tokens.
- `disclose("registry", section="Scope")` explains default registration limits. Hidden columns support factories. Verify actual geometry, versions and plugin availability separately. Missing documentation or empty dependencies never establish suitability.

## Refresh the release resource

Maintain the bilingual property tables together. They define the subject branches. Keep the [action guide](actions.md), [bar rules](bars.json) and public [docstrings](docstrings.md) in sync with verified examples. In the full development environment run these in order.

```sh
python scripts/audit_api.py
python scripts/audit_registries.py
python scripts/build_disclosure.py
python scripts/build_disclosure.py --check
```

Commit the generated inventory, registry and core resource with their sources. Schema version 1 identifies this disclosure format. The package version identifies the documented build. The catalogue is loaded into memory on first use and remains fixed for the process.
