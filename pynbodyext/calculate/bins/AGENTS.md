# Maintaining bin measurements

[Simplified Chinese](AGENTS.zh-CN.md) · [Calculator guide](../AGENTS.md) · [Examples](README.md) · [ADR-033](../../../docs/adr/0033-bin-measurements-and-posts.md) · [Adding scientific providers](../../extensions/AGENTS.md)

## Finding the implementation

| Change | Source | Regression tests |
| --- | --- | --- |
| Axes and membership | [nodes.py](nodes.py) combines axes, [axis_materializer.py](axis_materializer.py) resolves edges, [executor.py](executor.py) assigns particles | [Assignment](../../../tests/test_bin_assignment.py) |
| Live queries and caching | [result.py](result.py) exposes `BinNDResult`, [query.py](query.py) dispatches queries, [_query_cache.py](_query_cache.py) manages cached values | [Selections and cache](../../../tests/test_bins_cache_view.py) |
| Frame lifetime and scalar columns | [_scope.py](_scope.py), [columns.py](columns.py) and [ADR-081](../../../docs/adr/0081-composable-grid-measurements.md) | [Execution scopes](../../../tests/test_bin_execution_scopes.py), [selection](../../../tests/test_grid_selection.py) and [precision](../../../tests/test_per_bin_precision.py) |
| Shared measurements | [Provider interfaces](measurements/) and [private measurements](_measurements/) | [Shared results](../../../tests/test_shared_grid_measurements.py) and [fixed radial membership](../../../tests/test_fixed_radial_membership.py) |
| Field selection and archives | [arrays.py](arrays.py) defines dimension-specific fields, [archive.py](archive.py) creates `SavedBins` | [Saved bins](../../../tests/test_saved_bins.py) |
| Host protocols | [Profiles](profiles.py), [images](images.py) and [volumes](volumes.py) define typed plans and data contracts. [Field2D](arrays.py) and [MapJob](nodes.py) expose field operations. | [Postprocessing](../../../tests/test_composable_measurements.py) |
| Value conversions and shared column identities | [Adapters](_adapters/) connect selected fields to their target hosts and preserve recorded settings. | [Host isolation](../../../tests/test_post_host_boundaries.py) |
| Pixel edges and areas for live and saved fields | [_projection.py](_projection.py) | [Ownership](../../../tests/test_scientific_layout.py) |
| Scientific kernels | [Kernels](../../kernels/AGENTS.md) receive values. [Adapters](_adapters/) handle grid selection and host methods | [Radial fields](../../../tests/test_bin_radial_science.py) |
| SPH geometry, scatter and renderer integration | [_sph/geometry.py](_sph/geometry.py), [scatter.py](_sph/scatter.py), [upstream.py](_sph/upstream.py) | [Execution](../../../tests/test_sph_execution.py) |

## Adding a measurement

- Put operations on two-dimensional fields in [field_posts](../../extensions/field_posts/). Use `Post` with `family = "field"`. Choose `ImagePost`, `ProfilePost` or `VolumePost` for their respective hosts. Preserve bin order for field operations and pixel order for images. Keep archived measurements usable without loading particle providers.
- See [statistics.py](statistics.py) for `@statistic` and [extensions.py](extensions.py) for `@derived` and query versions. The [extension tests](../../../tests/test_bin_extensions.py) cover dependencies, reconstruction, invalidation and SPH support.
- Put scientific columns and query factories in [bin_derived](../../extensions/bin_derived/). [science.py](science.py) exposes the discovered shortcuts. Share numerical kernels with equivalent property calculators. Check units, axes, frames and definitions in the [radial measurement tests](../../../tests/test_bin_radial_science.py).
- [Postprocessors](../nodes/post.py) consume public values. Verify [recipe and storage round trips](../../../tests/test_composable_measurements.py) and run the [typing fixture](../../../tests/typing/bin_fields.py) with and without the project plugin.

## Check discovery

Use [query_factories()](science.py) and [DEFAULT_REGISTRY.derived_definitions()](registries.py)
to inspect read-only snapshots of committed registrations. The latter includes hidden columns.
Run `python scripts/build_disclosure.py --audit-docs` before regenerating the [release catalogue](../../../docs/adr/0069-flat-disclosure.md).
Verify [column documentation](../../../tests/test_bin_column_docs.py) and [snapshot links](../../../tests/test_registry_audit.py).

In a released build, `disclose(kind="derived", axes=("rxy",))` filters visible columns by the
declared coordinates and `disclose("binnd/derived/A2", level=2)` shows the field requirements.
On a measured grid use `grid.queries.names()` to account for live availability conditions.

## Keep imports lazy

Defer plotting imports until the call, as checked by the [import test](../../../tests/test_bins_import_weight.py).
Only [_pynbody_render.py](_sph/_pynbody_render.py) may call `pynbody.sph._render`. Check its [signature contract](../../../tests/test_pynbody_render_contract.py).
Follow [ADR-057](../../../docs/adr/0057-compatible-sph-execution.md) for projection scheduling and smoothing lengths.
Check [batch arithmetic](../../../tests/test_sph_execution.py) and [cache identity](../../../tests/test_sph_prepared.py)
before changing either path.
Follow [ADR-058](../../../docs/adr/0058-centre-sampled-sph.md) for native centre sampling.
Check [exact maps](../../../tests/test_sph_centre.py) and [tree reuse](../../../tests/test_sph_tree_reuse.py).
