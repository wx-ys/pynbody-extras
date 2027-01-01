# Arrays, dependencies and profiling

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md)

[Array helpers](arrays.py) read stored and derived fields through
`sim[name]`. Use `get_array(sim, "smooth")` for a value or `has_array` to
check availability. Derived fields can be missing from `sim.keys()`.

To match particles or tracers, pass unique reference IDs and the IDs to find.
The two arrays of row indices preserve query order and repetitions, omitting
missing IDs.

```python
from pynbodyext.util.arrays import match_ids

i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
assert i.tolist() == [2, 0, 2] and j.tolist() == [0, 2, 3]
```

- [camera.py](camera.py) provides `orientation_basis(normal, north=None)` for a shared plane. It returns the unit normal and the two horizontal and vertical directions used by projections, torques and circular orbits. `alignment_basis(normal, up=None)` keeps the historical in-plane direction for `AlignVec` and detached stellar harmonics.
- [deps.py](deps.py) provides `native_import_error()`, which returns the import exception or `None`. After a failure, `native_unavailable_reason()` distinguishes a missing build from a loading error. Use `require_native_symbol(name)` for a selected algorithm. It reports a missing binding in an older extension with rebuild advice.
- [_integers.py](_integers.py) checks counts and indices. Use `check_integer` to preserve recipe scalar types or `as_integer` when the caller needs a Python integer. Both accept Python and NumPy integers and reject booleans, durations and floats.
- [_type.py](_type.py) shares type aliases, annotation names and class path resolution.
- [perf.py](perf.py) measures elapsed time and memory usage with `profile_block` and `PerfStats`.
- [default.mplstyle](default.mplstyle) defines the project's Matplotlib style.

[Particle fields](_particle_fields.py) converts aligned scalar fields with snapshot context. Use `stored_field` for supplied IDs, simulator flags and measured vectors. It checks for a cached derivation and disables implicit derivation during the read. Use `particle_field` when a measurement also accepts the [local gas definitions](../snapshots/README.md). Use ordinary snapshot indexing for unrestricted native derivation. A copy-on-access fork recomputes a cached recipe from its own inputs. Leave its source unchanged.

[SPH chords](_sph_chords.py) clips finite rays for sightlines and cameras. These internal helpers take no calculator or display settings.

Use [`ray_sum(path, values, mean=False)`](rays.py) for a single prepared ray. Supply matching one-dimensional arrays of positive finite chord lengths and field values in consistent units. Filter missing samples first. Set `mean=True` for a path-weighted mean. An empty ray returns NaN. The shared reducer preserves small signed residuals in representable products.
