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

## What to request at each stage

The installed catalogue uses English. Schema 2 changes the default overview to L1.
Select a path once and request only the relevant level. A numeric level, its L label
and its name are equivalent. The five actions above are independent of depth.

| Level | Name | Use |
| --- | --- | --- |
| L0 | `names` | Check names and roles. |
| L1 | `summary` | Compare one-sentence summaries and follow links. This is the default. |
| L2 | `contract` | Inspect the signature, inputs, outputs and errors. A route gives prerequisites, steps and an assessment. |
| L3 | `science` | Read definitions, formulae, validity limits, warnings and references where documented. |
| L4 | `examples` | Inspect combinations, related operations and worked calls. |
| L5 | `implementation` | Locate the implementation, read algorithm notes and follow [extension guidance by role](implementation.md). |

```python
from pynbodyext import disclose

page = disclose("api")                                  # 12 names, roles and summaries
public = disclose("api", compact=True, limit=None)
print(len(public))
all_tools = disclose("api", role="all", compact=True, limit=None)
gas = disclose("measure/gas", listing=True)
flux = disclose("measure/gas/flows", compact=True)
derived = disclose("registry/derived", compact=True)      # registration paths as keys
measurements = disclose("pynbodyext.properties", role="measurement", compact=True)
methods = disclose("pynbodyext.properties.FourierModes", role="method", compact=True)
name = "pynbodyext.properties.RadialMassFlux"
assert flux[name] == public[name] == disclose(name)["summary"]
```

An unfiltered API listing selects public classes and functions. `class` covers all class roles.
Use `function`, a specific role such as `postprocessor`, or `method`, `property` or `member`
to narrow the selection. `all` adds audited member definitions, including inherited
definitions counted once. Use `listing=True` to flatten a branch. A role or compact mode
also selects this view. Compact results map qualified names to L1 summaries or L0 roles.
Use any key as a path. Inspect `Aliases` before importing. A definition without a public
alias carries no public guarantee. The audit also records modules, constants and internal
candidates outside this tool listing.

Lists default to 12 rows. Pass `offset=next_offset` on ordinary pages, or set a known
page size and advance `offset` yourself for compact dictionaries. Use `limit=None`
only for a complete export. Other page sizes range from 1 to 100. Text pages default
to 4,000 characters. Continue with `start=next_start` and a `max_chars` up to 16,000.
These are character limits on `content`. The metadata and structured fields are separate.

## Find a measurement without knowing its name

```python
from pynbodyext import disclose

hits = disclose(query="net mass outflow shell", routes=True, limit=3)
task = "measure/gas/flows"
goals = disclose(disclose(task)["matrix"])["children"]
choice = disclose(task, goal="shell_flux", source="particles")
path = choice["path"]
contract = disclose(path, level=2)
blocked = disclose(path, fields=["pos", "mass", "rmin", "rmax"])
assert blocked["assessment"]["missing"] == ["vel"]
entry = contract["details"]["entry"]
parameters = disclose(entry, level="contract")
definition = disclose(path, level="L3")
composition = disclose(path, level=4)
extension = disclose(entry, level=5)
output = disclose(path, section="Output")["content"]
workflow = disclose("measure/gas", section="Workflow")["content"]
```

Try `disclose(query="half mass radius", routes=True, limit=3)` and open the
candidate's `level=2` requirements before choosing an estimator. Route search also
recognises a small Chinese vocabulary. The returned catalogue stays in English.

| Question | Chinese term | Entry and first decision |
| --- | --- | --- |
| Half mass radius | 恒星半质量半径 | `ParamContain` with the same selection as the total mass. Choose 3D or projected radius and a percentile method. |
| Rotation support | 旋转支撑 | `KappaRot` for the ratio of energies. Set the centre, velocity zero and rotation axis first. |
| Gas mass flux | 气体质量流率 | `RadialMassFlux` for a spherical shell. Check the sign convention and shell thickness. |
| SPH camera | SPH 相机 | `viz.scene(gas).sph()` for finite rays through smoothing kernels. Specify the camera and smoothing length. |

Use short English terms with `routes=True` to rank candidates by quantity, input type
and prerequisites. Ordinary `query` searches names, summaries and keywords.
Scope either search by path. A failed search cannot rule out an operation. Try another
term or browse a [matrix](matrices.md). Choose an exact goal and source before
declaring available inputs. With no path, a unique pair opens its route. Several matches
require a choice. `fields` and `checks` imply L2. Check units, selection and frame
independently even when the assessment is `ready`. L2 describes initial requirements
in `details.requires`, conditions in `details.checks`, upstream steps in `details.via`
and the final operation in `details.entry`. Open that API for its own parameters.

Read a single heading with `section` separately from `level` and evidence.
Headings accept a unique case-insensitive match. L2 includes declared member
`annotations` where present. These strings are never evaluated. At an action,
`details.entry` names an illustrative API. Open that name for its own signature.
Version metadata lives on the L0 and L1 overview and ordinary listing.
Use `Inputs`, `Output`, `Definition`, `Composition` or `Example` where listed.
Linked sections identify `entry` and `source_section`. See the [seven workflows](workflows.md)
or read `disclose("examples/stellar_bars.py", section="Source")`. For a windowed bar
estimate use `disclose("measure/bars/window/stars", level=2)`. A saved profile
supports a different peak-ring estimate only with the required columns.

For a member at L3 or L4, `origin` identifies its own material (`member`), the actual receiver's workflow (`owner`), a factory's operation (`registration`) or the interface (`contract`). Follow `source` for shared material. A contract example assumes a supplied `receiver` or `cls` and named inputs. It checks call binding only. Linked registrations expose `entry` and `source_section`. Other material can still yield `unavailable`. A `?` signature is unknown. Check `disclose("registry", section="Scope")` for limits on default registrations. Paths resembling files are catalogue keys. The reader never opens a caller-supplied file.

## Refresh the release resource

Add the implementation and a [conforming docstring](docstrings.md). The optional Discovery section supplies scientific routes without another topic or matrix entry. Existing curated branches, [action guide](actions.md) and [bar rules](bars.json) remain in effect. Refresh in a trusted checkout with the full development environment including the native extension.

```sh
uv run --no-sync python scripts/refresh_disclosure.py
uv run --no-sync python scripts/refresh_disclosure.py --check
```

The first command (or `make disclosure`) regenerates the API inventory, default registry and core resource in order. The second checks freshness without writing and runs under `make check`. Install hooks with `uv run --no-sync pre-commit install` for automatic refresh on relevant commits. Review and stage generated files with the source and rebuild the distribution for release. The reader loads the schema 2 catalogue once per process. Start a fresh process after updating. Runtime registrations do not change the published inventory.
