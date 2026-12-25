# Choose a tool from the installed catalogue

[简体中文](disclosure.zh-CN.md) · [Analysis guide](README.md) · [Authoring](docstrings.md) · [ADR-069](../adr/0069-flat-disclosure.md)

`pynbodyext.disclose()` returns a flat dictionary of selection IDs and English summaries.
It reads an installed snapshot using only the standard library. Reading a name, contract
or code sample never invokes a calculation or imports an optional scientific backend.

## Select by kind and system

```python
from pynbodyext import disclose

tools = disclose()
assert "calculator/BinND" in tools
assert "filter/Sphere" in disclose(kind="filter")
assert "transformer/AlignVec" in disclose(kind="transformer")
assert "post/profile.bar" in disclose(kind="post", system="profile")
assert "post/image.smooth" in disclose(kind="post", system="image")
page = disclose(kind="calculator", compact=False, limit=10)
assert len(page["items"]) == 10 and page["next_offset"] == 10
```

`kind` describes the capability. Calculators include measurements and single-source
postprocessors. Filters, transformers and pipelines have their own kinds. A Post
acts on a measured value or binds to a plan. For example `calculator/ImageClumps`
and `post/image.clumps` are distinct even though both have an ImageClumps import.
An ambiguous short name raises KeyError with candidate IDs. Keep the ID returned
by the list. It is independent of a Python import path or stored recipe identity.

`system` describes the host. Use `graph` for general graph tools, `binnd` for grids,
or `profile`, `image`, `volume`, `observation`, `field` and `value` as appropriate.
Use `query="smooth"` for a case-insensitive substring of a name, alias or summary.
Use `level=0` for IDs only. The default returns all matches. Request `compact=False`
for items, total and next_offset, then pass that offset with the same selectors.
The last page has a null next_offset. Limit a page to 1–100 entries or use None for all.

## Follow a column to its factory

```python
from pynbodyext import disclose

columns = disclose(kind="derived", axes=("rxy",))
assert "binnd/derived/A2" in columns
assert "binnd/derived/A2" not in disclose(axes=("r",))
info = disclose("binnd/derived/A2", level=2)["details"]
assert info["particles"] == ["pos", "mass"] and not info["allow_sph"]
factory = disclose("binnd/query/" + info["factory"], level=2)["details"]
assert "A2" in factory["outputs"]
assert "fourier_amplitude" in factory["outputs"]
assert "binnd/derived/fourier_amplitude" not in columns
```

Within binnd, choose `derived`, `query`, `statistic`, `bin_transform`, `axis` or `syntax`.
The `view` kind lists image receivers. A field transform such as `abs` differs from
a particle transformer. Grammar examples represent an open space of expressions.
The interpolated percentile and inverse-CDF percentile keep different definitions.

`axes` filters physical coordinates in order. It never checks a live condition, SPH
inputs, units, particle family or frame. Check `plan.queries.describe(key)` on
a plan and `grid.queries.properties()` on a live grid. Check `saved.keys()` before
reading an archive. A factory's outputs describe possible selections, including
parameter-specific and hidden columns. Follow the column's `selector` example.
Use `include_hidden=True` or an exact ID to inspect hidden records. Request them
through the factory in real calculations.

## Open one contract or section

```python
from pynbodyext import disclose

key = "post/profile.bar"
contract = disclose(key, level=2)["details"]
assert contract["requires"] == ["A2", "angle2"]
assert contract["conditional_requires"]["pattern_speed"] == ["pattern_speed2"]
text = disclose(key, section="Notes", max_chars=80)
assert len(text["content"]) <= 80
assert ">>>" in disclose(key, level=4)["content"]
assert "PeakBar" in disclose(key, level=5)["implementation"]
assert "source" in disclose("calculator/BarStructure", level=2)["signature"]
```

| Level | Material |
| --- | --- |
| L0 | IDs |
| L1 | Summary and overview |
| L2 | Effective signature, parameters including Other Parameters, returns, attributes, exceptions, registration constraints |
| L3 | Description, Notes, Warnings, References and declared conditional requirements |
| L4 | Examples and See Also. Check stated prerequisites before running them |
| L5 | Implementation, source location, aliases and extension guidance |

Use `section=` without `level=` for one heading. Follow `next_start` with `start=`
to continue a text page of 1–16000 characters. `requires` lists upstream columns
under default settings. A null value requires configuration, and an absent key
means there is no declaration. An empty list makes no claim about particle inputs.

## Migration and release checks

Schema 3 replaces the five-action root and removes domain, goal, source and evidence
routing. Look up the API directly and verify the scientific choices independently.
Use `disclose("api", role="function", compact=True)` to search reference material
outside the default tools and `disclose("pynbodyext.calculate.Bin1D", role="method", compact=True)`
for bound members. Guide and example paths still work, for example
`disclose("docs/agent/workflows.md", section="gas")`. Public Python imports remain valid.
The runtime snapshot never scans local plugins. Rebuild after changing a provider.

```sh
python scripts/build_disclosure.py --audit-docs
python scripts/refresh_disclosure.py
python scripts/refresh_disclosure.py --check
```

[Authoring rules](docstrings.md) describe validation and the [audit](audit.md)
distinguishes the reference inventory from the default tool list.
