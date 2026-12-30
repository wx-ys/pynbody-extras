# Maintaining numerical kernels

[简体中文](AGENTS.zh-CN.md) · [Parent guide](../AGENTS.md) · [Module map](README.md) · [ADR-067](../../docs/adr/0067-framework-boundaries.md)

1. Work on explicit numerical inputs. Keep imports independent of calculate,
   extensions, imaging, products, visualization and storage. Use the
   [utility layer](../util/AGENTS.md) for common unit and particle checks.
2. Keep particle membership, axes, query caches and conversions from stored
   columns in [bins](../calculate/bins/AGENTS.md). Keep calculator configuration,
   registration and recipe construction in the [host or provider](../extensions/AGENTS.md).
3. Test the shared routine on its own and via its live and detached callers.
   Check units, empty selections, masks, boundary inclusion and rounding.
   Run [kernel tests](../../tests/test_numerical_kernels.py) and
   [dependency checks](../../tests/test_package_layers_contract.py).

## Shared array contracts

- [Column conversion](catalogue.py) keeps masked data distinct from unit metadata. Use `column_values` for measurements, `cut_in_column` for a threshold and `values_in_column` for coordinates in the primary frame. Preserve the source for outputs that still need a cosmological conversion. Use [integer_ids](../util/arrays.py) for particle keys to avoid rounding wide identifiers.
- [minimum_image](neighbourhood.py) accepts scalar or rectangular periods in displacement units. A tied half-period uses the nearest even image index. The estimator decides whether such a point is usable. Keep winding counts and coverage cuts explicit at the caller.
- Use [periodic_offset](neighbourhood.py) for a cubic box when both positions are available. It keeps subtraction roundoff for close neighbours across a seam and distinguishes rounded from exact half-period ties.
- [Grid kernels](grids.py) provide `grid_slices` and `real_fft_wavenumbers`. Supply physical labels in storage order. The returned axes follow x, y, z with separate symbols for odd derivatives at Nyquist.

Run `python -m pytest tests/test_numerical_kernels.py tests/test_catalogue_columns.py tests/test_filament_numerics.py` for these contracts.
