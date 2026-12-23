# Plan a simulation analysis

[简体中文](README.zh-CN.md) · [Package map](../../pynbodyext/README.md) · [Stellar-bar pilot](bars.md)

Start with [`pynbodyext.disclose()`](disclosure.md) in the installed package. Browse the
[five actions](actions.md) and request a single section at a time. Explore the
[seven worked analyses](workflows.md) through `disclose("measure/gas", section="Workflow")`
or request a single definition with `disclose("measure/gas/flows", section="Definition")`.

Use the [goal and input matrices](matrices.md) to compare reusable products and
particle measurements. Start from the quantity, available data and reference frame.
If two methods measure different physical quantities, resolve that choice before writing code.

| Task | Read first |
| --- | --- |
| Inspect data, select particles, set the frame | [AREPO](../arepo.md) · [Filters](../../pynbodyext/filters/README.md) · [Transforms](../../pynbodyext/transforms/README.md) |
| Measure galaxy structure | [Stellar bars](bars.md#choose) · [Shapes and sizes](../../pynbodyext/properties/README.md) |
| Study dynamics | [Rotation, stability, bars](../fields_and_dynamics.md) · [Gravity](../../pynbodyext/gravity/README.md) |
| Trace gas and feedback | [Clouds and transport](../gas_dynamics.md) · [Outflows](../formation_and_feedback.md) |
| Analyse stellar populations | [Formation histories](../formation_and_feedback.md) · [Starlight](../conservative_starlight.md) |
| Follow evolution and environment | [Histories](../gas_and_histories.md) · [Environment](../environments_and_spectra.md) |
| Compare populations | [Matching, stacking and uncertainty](../galaxy_populations.md) |
| Make observations and figures | [Scenes](../../pynbodyext/viz/README.md) · [Panels](../observation_panels.md) |
| Reuse and replay measurements | [Database and studies](../database.md) · [Result stores](../../pynbodyext/calculate/store/README.md) |
| Build a new measurement | [Bin and Post extensions](../../pynbodyext/calculate/bins/README.md) · [Calculator DAG](../../pynbodyext/calculate/README.md) |

## Stellar bars from a checkout

For an extra check against declared inputs, the [pilot selector](../../scripts/bar_discovery.py)
uses the standard library. Run from the repository root. It reads declarations and prints JSON.
It never opens a snapshot or executes a returned call.

```sh
python scripts/bar_discovery.py
python scripts/bar_discovery.py --goal speed
python scripts/bar_discovery.py --entry pynbodyext.properties.DehnenBar --section science
python scripts/bar_discovery.py --goal peak --source grid --geometry rxy --fields A2,angle2
python scripts/bar_discovery.py --goal window --source stars --fields pos,mass,vel --frame confirmed --section science
```

- For a known name, use `--entry` to get its summary or select a docstring section.
  This reference lookup makes no claim about available inputs. To check a task, use `--goal`.
- `choose` asks which rate is meant. `blocked` lists incompatible or missing evidence.
  `verify` lists unknowns. `ready` means the supplied declarations match.
- `stars` uses a prepared `sim.star` and, for annular measurements, a chosen `rings`
  plan on `rxy`. `grid` uses a live or stored stellar grid with boundaries.
  `profile` expects detached `ProfileData` named `profile`. State the actual axis for both.
  `modes` uses a `FourierModes` value called `data`. Confirm a single second harmonic with
  `--mode2 confirmed`. Omit `--fields` when coverage is unknown.
- Use `--frame confirmed` only after [checking the selection, units and frame](bars.md#inputs).
  Expand one ready route with `--section call`, `science` or `example`. Follow the
  [worked comparison](bars.md#verify) for composition and numerical tests.

For maintainers, see the [API audit](audit.md), [docstring contract](docstrings.md)
and [disclosure architecture](../adr/0059-progressive-disclosure.md).
