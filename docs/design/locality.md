# Evidence for local changes

[简体中文](locality.zh-CN.md) · [ADR-079](../adr/0079-local-contracts.md) · [Lookup](../agent/locate.md)

## Cold lookup exercise

Two independent readers without prior task history used the same four prompts, one on
`aef4c70` and one on the working tree during this change. Each started at AGENTS,
identified the owner, dependencies, tests and scientific constraints, and explained
which shared files would require editing. Neither modified the tree. Count distinct
files and the union of expanded line ranges per task, including tests and common
instructions. Exclude search hits, directory listings and tool output. These are
reading proxies from one trial, with different choices of excerpts. They are not
token counts or an estimate of savings at larger scales.

| Task and example | Files before → trial | Lines before → trial | Required manual central edits |
| --- | ---: | ---: | --- |
| Add a particle Calculator like AbundanceProfile | 19 → 18 | 784 → 748 | 0 for a standalone provider |
| Add a Postprocessor like SurfaceFlux | 20 → 19 | 751 → 848 | 0 for a standalone provider |
| Fix surface_flux | 16 → 14 | 756 → 764 | 0 for an implementation-only fix |
| Change the SavedResultRef contract | 30 → 23 | 1,066 → 890 | Coordinate the record and affected readers and writers |

The trial reader opened all 116 lines of the role guide, even for a six-line role,
and checked the discovery results independently. Both readers found the correct
owners. File counts fell on all four paths. Reading volume grew for two. The first
locator missed the keyword-only source test and indirect receipt serializers. That
led to role-ranked tests, same-file use sites and a [Study guide](../../pynbodyext/calculate/study/AGENTS.md)
for indirect consumers. The [four-task regression](../../tests/test_locate.py)
exercises the corrected lookup. Recheck actual reads after changes to the guide.

A third independent reader retried the four prompts after those corrections.
Including individual search hits, the reader displayed 14, 15, 15 and 42 files
and 521, 545, 454 and 634 distinct lines, respectively. Keep this observation
separate from the first pair because the counting rule differs. Examples of selected
ranges were `abundance.py:1–117`, the SurfaceFlux provider at `surfaces.py:132–191`,
its kernel at `surfaces.py:508–637` and the receipt definition at `table.py:43–81`.
The reader found 16 importing modules and four local receipt uses, then identified
a value passed through visualization loading and two serialization assertions by
inspection. The local guide now links these indirect paths. A format change still
warrants a broad consumer review.

## What to preserve

- For abundances compare weighted totals before taking the number ratio. Keep actual
  element masses, zero-denominator masks, the selected frame and physical radii.
  Run [abundance profiles](../../tests/test_abundance_profile.py) and [independent providers](../../tests/test_property_providers.py).
- For a value postprocessor use a single calculator source, with named Pipeline outputs
  for multiple inputs. Verify the [static arguments and replay](../../tests/test_postprocessors.py).
  Existing isolated imports already avoid central registration. Only curated aliases
  need a facade declaration. Name columns now follow that declaration in both languages.
- For flux, check face centres, physical axis order, units, density, area vectors and
  outward-positive signs against a closed surface and a linear field. Follow shared
  helpers to [transport](../../tests/test_surface_transport.py) and filament sampling.
- For receipts verify database UUID, full hash, typed input and immutable version, both
  successful and recovery cells, detached export and interactive replay. Look through
  [table validation](../../tests/test_study_table.py) and [version reads](../../tests/test_study_receipt_reads.py).
  Changing a serialized field requires a compatibility decision.

Use `python scripts/locate.py SYMBOL --json` to reproduce the implementation spans,
direct dependencies, possible callers and local tests. Expand a shared helper as
its own query. Check architecture with `python tests/import_graph.py --cycles`
and `python tests/import_graph.py --private-base origin/main`. Release checks still
cover all generated outputs and both distributions.

## Repeatable scope and release evidence

Run `python -I -S benchmarks/compare/local_context.py --baseline PATH` from this checkout.
Point PATH at a clean baseline tree. Both measurements use the same static rules. The
[report](../../benchmarks/compare/local_context.py) includes exact source spans, first tests,
consumer hints and import hotspots. It never executes the older checkout.

| Measure | aef4c70 | Candidate |
| --- | ---: | ---: |
| README / root AGENTS lines | 178 / 56 | 106 / 14 |
| Python modules / unique internal import edges | 539 / 2,267 | 540 / 2,272 |
| Cross-package private targets counted once per importing file | 742 | 661 |
| Deferred cyclic groups / participating directed edges | 3 / 60 | 2 / 48 |

The new timeline owner removes parallel validation. Database no longer participates
in a cycle. The node and display groups still need the explicit edge checks.
The private dependency total includes implementation modules, excluding named
shared protocols. It does not count dynamic dispatch. The initial source spans
for the four queries cover 100, 60, 66 and 34 lines respectively. They have 7, 2, 2
and 5 directly used internal bindings, including same-file helpers. Follow those
bindings when changing behavior. Do not interpret these spans as complete reading budgets.

## Numerical controls

[Tree and scatter](../../benchmarks/compare/tree_scatter.py) reproduced 96 exact tree
comparisons using 1,380 gas particles, peak-scaled direct error below 3.3e-15,
and 12,911 pairs across 200 independently enumerated slabs. The lookup ratio rounds
before squaring. [Native arrays](../../benchmarks/compare/native_arrays.py) also covers
deposition, velocity cubes, percentiles and projections.

For filament graph timing use 4,000 points from seed 1537, uniform on [0, 10)
in three dimensions, box sides (10, 9, 8) and consecutive node numbers.
Compare 2,000 disjoint pairs and one chain of 3,999 links. The median time per call
in seven sets of three calls went from 25.59 to 11.69 ms and 4.08 to 3.03 ms
respectively on the development machine. Check every output field before timing.
The two graphs and 24 small controls agreed exactly. There is no timing gate.
See [topology controls](../../tests/test_filament_numerics.py) and
[shared particle histories](../../tests/test_particle_history_integration.py).
